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

package steps

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"math"
	"net/http"
	"net/http/httptest"
	"reflect"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/stretchr/testify/require"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/connectors/ec"
	"github.com/llm-d/llm-d-router/pkg/coordinator/connectors/kv"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	coordmetrics "github.com/llm-d/llm-d-router/pkg/coordinator/metrics"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
)

// sseServer returns an upstream that asserts the forced request enabled
// streaming and usage, then writes the given SSE data frames followed by [DONE].
// capturedBody receives the decoded request body for the caller to inspect.
func sseServer(t *testing.T, frames []string, capturedBody *map[string]any) *httptest.Server {
	t.Helper()
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		var parsed map[string]any
		_ = json.Unmarshal(raw, &parsed)
		if capturedBody != nil {
			*capturedBody = parsed
		}

		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		flusher := w.(http.Flusher)
		for _, f := range frames {
			fmt.Fprintf(w, "data: %s\n\n", f)
			flusher.Flush()
		}
		fmt.Fprint(w, "data: [DONE]\n\n")
		flusher.Flush()
	}))
}

// newForceStreamStep builds a decode step with force-streaming on and the given
// buffer size, and registers a fresh metrics registry the caller reads back.
func newForceStreamStep(t *testing.T, serverURL, bufferSize string) (*DecodeStep, *prometheus.Registry) {
	t.Helper()
	reg := prometheus.NewRegistry()
	require.NoError(t, coordmetrics.Register(reg))
	coordmetrics.Reset()

	gwClient := gateway.New(config.GatewayConfig{Address: serverURL})
	// Pin the per-request cap to the whole budget so these tests exercise budget
	// and ceiling behavior with a single request free to reserve all of it; the
	// default cap (a fixed 256KiB, clamped to the budget only when smaller) is
	// covered separately.
	step, err := newForcedDecodeStep(t, gwClient, bufferSize, bufferSize, map[string]any{})
	require.NoError(t, err)
	return step.(*DecodeStep), reg
}

// newForcedDecodeStep builds a decode step from params and enables
// force-streaming on it with the given pipeline-level sizes.
func newForcedDecodeStep(t *testing.T, gwClient *gateway.Client, bufferSize, maxRequestSize string, params map[string]any) (pipeline.Step, error) {
	t.Helper()
	step, err := NewDecodeStep(gwClient, params)
	if err != nil {
		return nil, err
	}
	return step, EnableForceStream([]pipeline.Step{step}, bufferSize, maxRequestSize, "")
}

const (
	forceStreamTotalMetric         = "llm_d_coordinator_force_stream_total"
	forceStreamBufferedBytesMetric = "llm_d_coordinator_force_stream_buffered_bytes"
)

func forceStreamCount(t *testing.T, reg *prometheus.Registry, result string) float64 {
	t.Helper()
	return gatherLabeled(t, reg, forceStreamTotalMetric, "result", result)
}

// forceStreamCountModel reads force_stream_total for one (model_name, result)
// pair, so a test can assert the counter is scoped by model.
func forceStreamCountModel(t *testing.T, reg *prometheus.Registry, model, result string) float64 {
	t.Helper()
	mfs, err := reg.Gather()
	require.NoError(t, err)
	for _, mf := range mfs {
		if mf.GetName() != forceStreamTotalMetric {
			continue
		}
		for _, m := range mf.GetMetric() {
			labels := map[string]string{}
			for _, l := range m.GetLabel() {
				labels[l.GetName()] = l.GetValue()
			}
			if labels["model_name"] == model && labels["result"] == result {
				return m.GetCounter().GetValue()
			}
		}
	}
	return 0
}

// forceStreamGauge sums the buffered-bytes gauge over every step.
func forceStreamGauge(t *testing.T, reg *prometheus.Registry) float64 {
	t.Helper()
	mfs, err := reg.Gather()
	require.NoError(t, err)
	total := 0.0
	for _, mf := range mfs {
		if mf.GetName() != forceStreamBufferedBytesMetric {
			continue
		}
		for _, m := range mf.GetMetric() {
			total += m.GetGauge().GetValue()
		}
	}
	return total
}

// forceStreamGaugeByStep reads the buffered-bytes gauge for each step label. It
// takes no *testing.T, so an upstream handler can call it mid-request.
func forceStreamGaugeByStep(reg prometheus.Gatherer) (map[string]float64, error) {
	mfs, err := reg.Gather()
	if err != nil {
		return nil, err
	}
	byStep := map[string]float64{}
	for _, mf := range mfs {
		if mf.GetName() != forceStreamBufferedBytesMetric {
			continue
		}
		for _, m := range mf.GetMetric() {
			for _, l := range m.GetLabel() {
				if l.GetName() == "step" {
					byStep[l.GetValue()] = m.GetGauge().GetValue()
				}
			}
		}
	}
	return byStep, nil
}

func gatherLabeled(t *testing.T, reg *prometheus.Registry, name, label, value string) float64 {
	t.Helper()
	mfs, err := reg.Gather()
	require.NoError(t, err)
	for _, mf := range mfs {
		if mf.GetName() != name {
			continue
		}
		for _, m := range mf.GetMetric() {
			for _, l := range m.GetLabel() {
				if l.GetName() == label && l.GetValue() == value {
					return m.GetCounter().GetValue()
				}
			}
		}
	}
	return 0
}

func TestForceStreamLossy(t *testing.T) {
	// chat and text requests that may carry tool/function calls or logprobs are lossy.
	require.True(t, forceStreamLossy(sseShapeChat, map[string]any{"tools": []any{map[string]any{"type": "function"}}}))
	require.True(t, forceStreamLossy(sseShapeChat, map[string]any{"functions": []any{map[string]any{"name": "f"}}}))
	require.True(t, forceStreamLossy(sseShapeChat, map[string]any{"logprobs": true}))
	require.True(t, forceStreamLossy(sseShapeText, map[string]any{"logprobs": 3}))
	// On the legacy Completions API logprobs is a count; its presence (even 0)
	// requests the sampled token's logprob, which the reassembler drops, so a
	// numeric value of any size is lossy. JSON decodes the count to float64.
	require.True(t, forceStreamLossy(sseShapeText, map[string]any{"logprobs": 0}))
	require.True(t, forceStreamLossy(sseShapeText, map[string]any{"logprobs": float64(0)}))

	// vLLM chat reasoning (delta.reasoning) is not folded, so a chat
	// request that activates thinking via chat_template_kwargs.enable_thinking or
	// reasoning_effort is lossy and takes the pass-through.
	require.True(t, forceStreamLossy(sseShapeChat, map[string]any{"chat_template_kwargs": map[string]any{"enable_thinking": true}}))
	require.True(t, forceStreamLossy(sseShapeChat, map[string]any{"chat_template_kwargs": map[string]any{"thinking": true}}))
	require.True(t, forceStreamLossy(sseShapeChat, map[string]any{"reasoning_effort": "high"}))

	// Absent, empty, or false forms are not lossy.
	require.False(t, forceStreamLossy(sseShapeChat, map[string]any{}))
	require.False(t, forceStreamLossy(sseShapeChat, map[string]any{"tools": []any{}}))
	require.False(t, forceStreamLossy(sseShapeChat, map[string]any{"logprobs": false}))
	require.False(t, forceStreamLossy(sseShapeChat, map[string]any{"chat_template_kwargs": map[string]any{"enable_thinking": false}}))
	require.False(t, forceStreamLossy(sseShapeChat, map[string]any{"chat_template_kwargs": map[string]any{"thinking": false}}))
	require.False(t, forceStreamLossy(sseShapeChat, map[string]any{"reasoning_effort": ""}))
	// Reasoning is a chat concept; the text shape has no reasoning to drop.
	require.False(t, forceStreamLossy(sseShapeText, map[string]any{"reasoning_effort": "high"}))

	// The responses shape emits the upstream object verbatim, so it is never lossy
	// even when the request declares these fields.
	require.False(t, forceStreamLossy(sseShapeResponses, map[string]any{"tools": []any{map[string]any{"type": "function"}}}))
	// The generate route reads logprobs from sampling_params, not the top level.
	require.False(t, forceStreamLossy(sseShapeGenerate, map[string]any{"logprobs": true}))

	// The generate fold drops logprobs, so a sampling_params that sets either
	// count is lossy. 0 still returns the chosen token's logprob and -1 the whole
	// vocabulary; only an absent or null value requests none.
	for _, field := range []string{"logprobs", "prompt_logprobs"} {
		for _, v := range []any{float64(0), float64(5), float64(-1)} {
			require.True(t, forceStreamLossy(sseShapeGenerate, map[string]any{"sampling_params": map[string]any{field: v}}), "%s=%v", field, v)
		}
		require.False(t, forceStreamLossy(sseShapeGenerate, map[string]any{"sampling_params": map[string]any{field: nil}}), "%s=null", field)
	}
	require.False(t, forceStreamLossy(sseShapeGenerate, map[string]any{"sampling_params": map[string]any{"max_tokens": float64(8)}}))
	require.True(t, forceStreamLossy(sseShapeGenerate, map[string]any{"sampling_params": map[string]any{"logprobs": json.RawMessage(`2`)}}),
		"a raw value is resolved before the check")

	// The messages shape folds only text blocks, so a request declaring tools is
	// lossy (tool_use blocks would be dropped); logprobs/reasoning are not Messages
	// concepts and do not gate it.
	require.True(t, forceStreamLossy(sseShapeMessages, map[string]any{"tools": []any{map[string]any{"name": "get_weather"}}}))
	require.False(t, forceStreamLossy(sseShapeMessages, map[string]any{"tools": []any{}}))
	require.False(t, forceStreamLossy(sseShapeMessages, map[string]any{}))
	require.False(t, forceStreamLossy(sseShapeMessages, map[string]any{"logprobs": true}))

	// A Messages request that turns thinking on streams thinking blocks the fold
	// drops, so it is lossy. adaptive lets the model think too; disabled does not.
	require.True(t, forceStreamLossy(sseShapeMessages, map[string]any{"thinking": map[string]any{"type": "enabled", "budget_tokens": 1024}}))
	require.True(t, forceStreamLossy(sseShapeMessages, map[string]any{"thinking": map[string]any{"type": "adaptive"}}))
	require.False(t, forceStreamLossy(sseShapeMessages, map[string]any{"thinking": map[string]any{"type": "disabled"}}))
	require.False(t, forceStreamLossy(sseShapeMessages, map[string]any{"thinking": nil}))
	// thinking is a Messages field; chat turns reasoning on with its own fields.
	require.False(t, forceStreamLossy(sseShapeChat, map[string]any{"thinking": map[string]any{"type": "enabled"}}))

	// prompt_logprobs and use_beam_search take the pass-through. vLLM v0.31 rejects
	// prompt_logprobs=1 and completions beam search with stream=true, and a stream
	// carries no prompt logprobs even for prompt_logprobs=0.
	for _, shape := range []sseShape{sseShapeChat, sseShapeText} {
		require.True(t, forceStreamLossy(shape, map[string]any{"prompt_logprobs": 1}))
		require.True(t, forceStreamLossy(shape, map[string]any{"prompt_logprobs": float64(0)}))
		require.True(t, forceStreamLossy(shape, map[string]any{"prompt_logprobs": float64(-1)}))
		require.True(t, forceStreamLossy(shape, map[string]any{"use_beam_search": true}))
		require.False(t, forceStreamLossy(shape, map[string]any{"prompt_logprobs": nil}))
		require.False(t, forceStreamLossy(shape, map[string]any{"use_beam_search": false}))
	}

	// return_prompt_text adds the rendered prompt to the chat reply, which the fold
	// does not keep; generate's top-level return_token_ids adds the prompt's token
	// ids and multimodal placeholders the same way.
	require.True(t, forceStreamLossy(sseShapeChat, map[string]any{"return_prompt_text": true}))
	require.False(t, forceStreamLossy(sseShapeChat, map[string]any{"return_prompt_text": false}))
	require.True(t, forceStreamLossy(sseShapeGenerate, map[string]any{"return_token_ids": true}))
	require.False(t, forceStreamLossy(sseShapeGenerate, map[string]any{"return_token_ids": false}))

	// vLLM's generate route rejects sampling_params.prompt_logprob_token_ids with
	// stream=true, and its stream has no field for those scores.
	require.True(t, forceStreamLossy(sseShapeGenerate, map[string]any{"sampling_params": map[string]any{"prompt_logprob_token_ids": []any{1, 2}}}))

	// return_token_ids makes the chat and text replies carry token ids the fold
	// drops, so a request that sets it is lossy; false or absent is not.
	require.True(t, forceStreamLossy(sseShapeChat, map[string]any{"return_token_ids": true}))
	require.True(t, forceStreamLossy(sseShapeText, map[string]any{"return_token_ids": true}))
	require.False(t, forceStreamLossy(sseShapeChat, map[string]any{"return_token_ids": false}))
}

// TestForceStreamLossy_RawMessageFields guards the production body shape: the
// coordinator decodes only an allow-list of request fields, so tools, logprobs, and
// reasoning arrive as json.RawMessage, not native Go values. forceStreamLossy must
// resolve them (via reqcommon.FieldValue) rather than type-assert, or a lossy
// request would be force-streamed and silently drop the field.
func TestForceStreamLossy_RawMessageFields(t *testing.T) {
	// rawBody decodes a JSON request the way the coordinator's handler does: only
	// the inspected fields become Go values; everything else stays json.RawMessage.
	rawBody := func(t *testing.T, jsonBody string) map[string]any {
		t.Helper()
		var fields map[string]json.RawMessage
		require.NoError(t, json.Unmarshal([]byte(jsonBody), &fields))
		inspected := map[string]bool{reqcommon.FieldModel: true, reqcommon.FieldStream: true}
		body := make(map[string]any, len(fields))
		for k, v := range fields {
			if inspected[k] {
				var decoded any
				require.NoError(t, json.Unmarshal(v, &decoded))
				body[k] = decoded
			} else {
				body[k] = v // json.RawMessage, exactly as production leaves it
			}
		}
		return body
	}

	lossy := []struct {
		name string
		json string
	}{
		{"tools", `{"model":"m","stream":false,"tools":[{"type":"function"}]}`},
		{"functions", `{"model":"m","stream":false,"functions":[{"name":"f"}]}`},
		{"logprobs true", `{"model":"m","stream":false,"logprobs":true}`},
		{"logprobs count", `{"model":"m","stream":false,"logprobs":3}`},
		{"enable_thinking", `{"model":"m","stream":false,"chat_template_kwargs":{"enable_thinking":true}}`},
		{"thinking", `{"model":"m","stream":false,"chat_template_kwargs":{"thinking":true}}`},
		{"reasoning_effort", `{"model":"m","stream":false,"reasoning_effort":"high"}`},
	}
	for _, tc := range lossy {
		t.Run("lossy/"+tc.name, func(t *testing.T) {
			require.True(t, forceStreamLossy(sseShapeChat, rawBody(t, tc.json)),
				"a lossy field as json.RawMessage must still be detected")
		})
	}

	// A plain request with no lossy field stays force-streamable.
	require.False(t, forceStreamLossy(sseShapeChat,
		rawBody(t, `{"model":"m","stream":false,"messages":[{"role":"user","content":"hi"}]}`)))

	// The Messages shape resolves tools through the same path: a json.RawMessage
	// tools array is detected, a plain request is not.
	require.True(t, forceStreamLossy(sseShapeMessages,
		rawBody(t, `{"model":"m","stream":false,"tools":[{"name":"get_weather"}]}`)))
	require.True(t, forceStreamLossy(sseShapeMessages,
		rawBody(t, `{"model":"m","stream":false,"thinking":{"type":"enabled","budget_tokens":1024}}`)))
	require.False(t, forceStreamLossy(sseShapeMessages,
		rawBody(t, `{"model":"m","stream":false,"messages":[{"role":"user","content":"hi"}]}`)))
}

// TestForceStreamBody_StreamOptions checks the forced body enables streaming and,
// for the chat and text shapes, requests include_usage while preserving any
// stream_options the client already sent, without mutating the source body.
func TestForceStreamBody_StreamOptions(t *testing.T) {
	t.Run("replaces the client's stream_options with include_usage only", func(t *testing.T) {
		// The handler leaves stream_options undecoded, as json.RawMessage. vLLM
		// rejects stream_options on a non-streaming request, so a non-streaming
		// client has none worth keeping: the forced body asks for usage only.
		src := map[string]any{
			"model":          "m",
			"stream":         false,
			"stream_options": json.RawMessage(`{"continuous_usage_stats":true}`),
		}
		body := forceStreamBody(src, sseShapeChat)

		require.Equal(t, true, body["stream"])
		require.Equal(t, map[string]any{"include_usage": true}, body["stream_options"])

		// The shared source body is left untouched.
		require.Equal(t, false, src["stream"])
		require.Equal(t, json.RawMessage(`{"continuous_usage_stats":true}`), src["stream_options"])

		// A decoded map is replaced the same way: no client option is carried into
		// the forced request.
		decoded := forceStreamBody(map[string]any{"model": "m", "stream_options": map[string]any{"continuous_usage_stats": true}}, sseShapeChat)
		require.Equal(t, map[string]any{"include_usage": true}, decoded["stream_options"])
	})

	t.Run("adds stream_options when the client sent none", func(t *testing.T) {
		body := forceStreamBody(map[string]any{"model": "m"}, sseShapeText)
		opts := body["stream_options"].(map[string]any)
		require.Equal(t, true, opts["include_usage"])
	})

	t.Run("requests include_usage for generate", func(t *testing.T) {
		body := forceStreamBody(map[string]any{"model": "m", "token_ids": []any{1}}, sseShapeGenerate)
		opts := body["stream_options"].(map[string]any)
		require.Equal(t, true, opts["include_usage"], "vLLM's generate stream reports usage only when asked")
	})

	t.Run("no stream_options for responses or messages", func(t *testing.T) {
		for _, shape := range []sseShape{sseShapeResponses, sseShapeMessages} {
			body := forceStreamBody(map[string]any{"model": "m"}, shape)
			require.Equal(t, true, body["stream"])
			_, has := body["stream_options"]
			require.False(t, has, "these shapes carry no stream_options")
		}
	})
}

func TestForceStream_ParamsOptional(t *testing.T) {
	gwClient := gateway.New(config.GatewayConfig{})

	// Until the pipeline enables it, force-streaming stays off, so an operator
	// who configures no force_stream keys keeps the pass-through.
	off, err := NewDecodeStep(gwClient, map[string]any{})
	require.NoError(t, err)
	require.Nil(t, off.(*DecodeStep).budget, "no budget is allocated while force_stream is off")

	// force_stream on with no buffer size: the default budget applies, so the
	// size settings are optional even when the feature is enabled.
	on, err := newForcedDecodeStep(t, gwClient, "", "", map[string]any{})
	require.NoError(t, err)
	ds := on.(*DecodeStep)
	require.NotNil(t, ds.budget, "force_stream on without a buffer size uses the default budget")
	require.Equal(t, int64(1<<30), ds.budget.max, "the default buffer budget is 1GiB")
	require.Equal(t, int64(256<<10), ds.budget.perRequestMax, "the default per-request cap is 256KiB")
}

// TestForceStream_ClientRequestedStreaming_Skipped verifies the !reqCtx.Stream
// guard: a client that already asked for streaming is never force-streamed. The
// request takes the normal pass-through, so the client receives the upstream SSE
// verbatim and no force-stream outcome is recorded.
func TestForceStream_ClientRequestedStreaming_Skipped(t *testing.T) {
	frames := []string{
		`{"id":"c","model":"m","choices":[{"index":0,"delta":{"role":"assistant","content":"hi"}}]}`,
		`{"id":"c","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}`,
	}
	server := sseServer(t, frames, nil)
	defer server.Close()

	step, reg := newForceStreamStep(t, server.URL, "1GiB")
	recorder := httptest.NewRecorder()
	reqCtx := &pipeline.RequestContext{
		RequestID:        "req-streaming",
		OriginalPath:     reqcommon.PathChatCompletions,
		Model:            "llama-3",
		Stream:           true,
		KVTransferParams: map[string]any{},
		Body:             map[string]any{"model": "llama-3", "stream": true},
		ResponseWriter:   recorder,
	}

	require.NoError(t, step.Execute(context.Background(), reqCtx))

	httpResult := recorder.Result()
	require.Equal(t, "text/event-stream", httpResult.Header.Get("Content-Type"),
		"a streaming client gets the upstream SSE verbatim, not a reassembled JSON reply")
	body, _ := io.ReadAll(httpResult.Body)
	require.Contains(t, string(body), "[DONE]", "the raw SSE stream is passed through")

	// None of the force-stream outcomes fire: the request never entered the branch.
	for _, rv := range []string{
		coordmetrics.ForceStreamResultForced,
		coordmetrics.ForceStreamResultFallbackBudget,
		coordmetrics.ForceStreamResultFallbackUnbounded,
		coordmetrics.ForceStreamResultFallbackUnsupported,
		coordmetrics.ForceStreamResultFallbackLossyFrame,
		coordmetrics.ForceStreamResultFallbackUnreadable,
	} {
		require.InDelta(t, 0.0, forceStreamCount(t, reg, rv), 1e-9, "no force-stream outcome for a streaming client: %s", rv)
	}
	require.InDelta(t, 0.0, forceStreamGauge(t, reg), 1e-9)
}

// TestForceStream_BudgetConfigErrors verifies that a malformed buffer-size or
// per-request-size value fails config load rather than running a silent default.
func TestForceStream_BudgetConfigErrors(t *testing.T) {
	gwClient := gateway.New(config.GatewayConfig{})
	cases := []struct {
		name                   string
		bufferSize, perRequest string
	}{
		{"zero buffer", "0", ""},
		{"negative buffer", "-1GiB", ""},
		{"non-numeric buffer", "abc", ""},
		{"zero per-request", "", "0"},
		{"non-numeric per-request", "", "nope"},
		{"per-request exceeds buffer", "1GiB", "2GiB"},
		{"buffer below envelope overhead", "1KiB", ""},
		{"per-request below envelope overhead", "1GiB", "1KiB"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := newForcedDecodeStep(t, gwClient, tc.bufferSize, tc.perRequest, map[string]any{})
			require.Error(t, err)
		})
	}
}

// TestForceStream_PerRequestCap_FallsBack verifies a request whose estimate
// exceeds the per-request cap takes the pass-through even when the shared budget
// is far larger, so one large request cannot claim the whole budget.
func TestForceStream_PerRequestCap_FallsBack(t *testing.T) {
	var upstreamBody map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(raw, &upstreamBody)
		_ = json.NewEncoder(w).Encode(map[string]any{"choices": []map[string]any{{"message": map[string]any{"content": "ok"}}}})
	}))
	defer server.Close()

	reg := prometheus.NewRegistry()
	require.NoError(t, coordmetrics.Register(reg))
	coordmetrics.Reset()
	gwClient := gateway.New(config.GatewayConfig{Address: server.URL})
	step, err := newForcedDecodeStep(t, gwClient, "1GiB", "4KiB", map[string]any{})
	require.NoError(t, err)

	// A generate request whose max_tokens would reserve far more than the 4KiB
	// per-request cap: it is bounded but too large, so it falls back rather than
	// claiming a large share of the 1GiB budget.
	recorder := httptest.NewRecorder()
	reqCtx := &pipeline.RequestContext{
		RequestID:        "req-big",
		OriginalPath:     reqcommon.PathVLLMGenerate,
		Model:            "llama-3",
		Stream:           false,
		KVTransferParams: map[string]any{},
		Body: map[string]any{
			"model": "llama-3", "stream": false,
			"token_ids":       []any{1, 2, 3},
			"sampling_params": map[string]any{"max_tokens": 100000},
		},
		ResponseWriter: recorder,
	}

	require.NoError(t, step.(*DecodeStep).Execute(context.Background(), reqCtx))

	require.Equal(t, false, upstreamBody["stream"], "a request over the per-request cap must pass through unchanged")
	require.InDelta(t, 1.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultFallbackUnbounded), 1e-9)
	require.InDelta(t, 0.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultForced), 1e-9)
}

// TestForceStream_HugeNNoTokenLimit_FallsBack covers the request the reviewer
// described end to end: stream:false, a huge n, and no max_tokens. With no token
// limit the request would reserve the flat per-request cap, so the n guard sends
// it down the pass-through instead, before any forced attempt.
func TestForceStream_HugeNNoTokenLimit_FallsBack(t *testing.T) {
	var streams []any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		var parsed map[string]any
		_ = json.Unmarshal(raw, &parsed)
		streams = append(streams, parsed["stream"])
		_ = json.NewEncoder(w).Encode(map[string]any{"choices": []map[string]any{{"index": 0, "text": "ok"}}})
	}))
	defer server.Close()

	step, reg := newForceStreamStep(t, server.URL, "1GiB")
	recorder := httptest.NewRecorder()
	reqCtx := &pipeline.RequestContext{
		RequestID:        "req-huge-n",
		OriginalPath:     reqcommon.PathCompletions,
		Model:            "llama-3",
		Stream:           false,
		KVTransferParams: map[string]any{},
		Body:             map[string]any{"model": "llama-3", "stream": false, "prompt": "hi", "n": float64(100000000)},
		ResponseWriter:   recorder,
	}

	require.NoError(t, step.Execute(context.Background(), reqCtx))
	require.Equal(t, []any{false}, streams, "no forced attempt; the pass-through serves the request once")
	require.InDelta(t, 1.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultFallbackUnbounded), 1e-9)
	require.InDelta(t, 0.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultForced), 1e-9)
	require.InDelta(t, 0.0, forceStreamGauge(t, reg), 1e-9, "nothing was reserved")
}

// TestForceStream_OversizedFrame_CeilingAbort verifies that a single SSE frame
// larger than the request's reservation trips the scanner's buffer limit, is
// counted error_ceiling, and falls back to the pass-through (not a generic read
// error, and not a 5xx): nothing reached the client, so the request is re-sent.
func TestForceStream_OversizedFrame_CeilingAbort(t *testing.T) {
	var big strings.Builder
	big.WriteString(`{"request_id":"g","choices":[{"index":0,"token_ids":[`)
	for i := 0; i < 2000; i++ {
		if i > 0 {
			big.WriteByte(',')
		}
		big.WriteString("12345")
	}
	big.WriteString(`]}]}`)
	passthroughReply := `{"request_id":"g","choices":[{"index":0,"token_ids":[1,2,3]}]}`
	var streams []any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		var parsed map[string]any
		_ = json.Unmarshal(raw, &parsed)
		streams = append(streams, parsed["stream"])
		if parsed["stream"] == true {
			w.Header().Set("Content-Type", "text/event-stream")
			w.WriteHeader(http.StatusOK)
			flusher := w.(http.Flusher)
			fmt.Fprintf(w, "data: %s\n\n", big.String())
			flusher.Flush()
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(passthroughReply))
	}))
	defer server.Close()

	// A 4KiB budget reserves roughly 2.3KiB for a max_tokens=1 generate request, so
	// the single ~12KB frame overflows the scanner buffer sized to that reservation.
	step, reg := newForceStreamStep(t, server.URL, "4KiB")

	recorder := httptest.NewRecorder()
	reqCtx := &pipeline.RequestContext{
		RequestID:        "req-bigframe",
		OriginalPath:     reqcommon.PathVLLMGenerate,
		Model:            "llama-3",
		Stream:           false,
		KVTransferParams: map[string]any{},
		Body: map[string]any{
			"model": "llama-3", "stream": false,
			"token_ids":       []any{1},
			"sampling_params": map[string]any{"max_tokens": 1},
		},
		ResponseWriter: recorder,
	}

	require.NoError(t, step.Execute(context.Background(), reqCtx), "an oversized frame must fall back, not 5xx")
	result := recorder.Result()
	require.Equal(t, http.StatusOK, result.StatusCode)
	body, _ := io.ReadAll(result.Body)
	require.JSONEq(t, passthroughReply, string(body))
	require.Equal(t, []any{true, false}, streams, "a forced attempt then a pass-through")
	require.InDelta(t, 1.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultErrorCeiling), 1e-9)
	require.InDelta(t, 0.0, forceStreamGauge(t, reg), 1e-9, "reservation released after the fallback")
}

// TestForceStream_TotalCarriesModelLabel verifies force_stream_total is scoped by
// model, so budget-exhaustion fallbacks can be attributed to a model's traffic.
func TestForceStream_TotalCarriesModelLabel(t *testing.T) {
	frames := []string{
		`{"id":"c-1","model":"llama-3","choices":[{"index":0,"delta":{"role":"assistant","content":"hi"}}]}`,
		`{"id":"c-1","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}`,
	}
	server := sseServer(t, frames, nil)
	defer server.Close()

	step, reg := newForceStreamStep(t, server.URL, "1GiB")
	recorder := httptest.NewRecorder()
	reqCtx := &pipeline.RequestContext{
		RequestID:        "req-model",
		OriginalPath:     reqcommon.PathChatCompletions,
		Model:            "llama-3",
		Stream:           false,
		KVTransferParams: map[string]any{},
		Body: map[string]any{
			"model": "llama-3", "stream": false,
			"messages": []any{map[string]any{"role": "user", "content": "hi"}},
		},
		ResponseWriter: recorder,
	}

	require.NoError(t, step.Execute(context.Background(), reqCtx))
	require.InDelta(t, 1.0, forceStreamCountModel(t, reg, "llama-3", coordmetrics.ForceStreamResultForced), 1e-9)
}

func TestForceStream_Chat_ReassemblesToJSON(t *testing.T) {
	frames := []string{
		`{"id":"c-1","model":"llama-3","choices":[{"index":0,"delta":{"role":"assistant","content":"Hello"}}]}`,
		`{"id":"c-1","choices":[{"index":0,"delta":{"content":" world"}}]}`,
		`{"id":"c-1","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}`,
		`{"id":"c-1","choices":[],"usage":{"prompt_tokens":5,"completion_tokens":2,"total_tokens":7}}`,
	}
	var upstreamBody map[string]any
	server := sseServer(t, frames, &upstreamBody)
	defer server.Close()

	step, reg := newForceStreamStep(t, server.URL, "1GiB")

	recorder := httptest.NewRecorder()
	reqCtx := &pipeline.RequestContext{
		RequestID:        "req-1",
		OriginalPath:     reqcommon.PathChatCompletions,
		Model:            "llama-3",
		Stream:           false,
		KVTransferParams: map[string]any{},
		Body: map[string]any{
			"model":      "llama-3",
			"stream":     false,
			"max_tokens": 16,
			"messages":   []any{map[string]any{"role": "user", "content": "hi"}},
		},
		ResponseWriter: recorder,
	}

	require.NoError(t, step.Execute(context.Background(), reqCtx))

	// The upstream must have been asked to stream with a trailing usage frame.
	require.Equal(t, true, upstreamBody["stream"], "force-stream must send stream:true upstream")
	opts, ok := upstreamBody["stream_options"].(map[string]any)
	require.True(t, ok, "force-stream must set stream_options")
	require.Equal(t, true, opts["include_usage"], "force-stream must request include_usage")

	result := recorder.Result()
	require.Equal(t, http.StatusOK, result.StatusCode)
	require.Equal(t, "application/json", result.Header.Get("Content-Type"),
		"client of a non-streaming request must receive JSON, not an event stream")

	respBody, _ := io.ReadAll(result.Body)
	require.NotEmpty(t, result.Header.Get("Content-Length"),
		"a buffered reply is written whole, so it carries a Content-Length")

	var got map[string]any
	require.NoError(t, json.Unmarshal(respBody, &got), "reassembled reply must be valid JSON")
	require.Equal(t, "chat.completion", got["object"])
	choices := got["choices"].([]any)
	require.Len(t, choices, 1)
	choice := choices[0].(map[string]any)
	msg := choice["message"].(map[string]any)
	require.Equal(t, "assistant", msg["role"])
	require.Equal(t, "Hello world", msg["content"])
	require.Equal(t, "stop", choice["finish_reason"])
	usage := got["usage"].(map[string]any)
	require.Equal(t, float64(7), usage["total_tokens"])

	require.InDelta(t, 1.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultForced), 1e-9)
	require.InDelta(t, 0.0, forceStreamGauge(t, reg), 1e-9, "reservation must be released after the reply")
}

func TestForceStream_Responses_ReassemblesToJSON(t *testing.T) {
	completed := `{"id":"resp-1","object":"response","model":"llama-3","status":"completed","output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"Hello world"}]}],"usage":{"input_tokens":5,"output_tokens":2,"total_tokens":7}}`
	frames := []string{
		`{"type":"response.created","response":{"id":"resp-1","model":"llama-3","status":"in_progress"}}`,
		`{"type":"response.output_text.delta","delta":"Hello"}`,
		`{"type":"response.output_text.delta","delta":" world"}`,
		`{"type":"response.completed","response":` + completed + `}`,
	}
	var upstreamBody map[string]any
	server := sseServer(t, frames, &upstreamBody)
	defer server.Close()

	step, reg := newForceStreamStep(t, server.URL, "1GiB")

	recorder := httptest.NewRecorder()
	reqCtx := &pipeline.RequestContext{
		RequestID:        "req-resp",
		OriginalPath:     reqcommon.PathResponses,
		Model:            "llama-3",
		Stream:           false,
		KVTransferParams: map[string]any{},
		Body: map[string]any{
			"model":             "llama-3",
			"stream":            false,
			"max_output_tokens": 16,
			"input":             "hi",
		},
		ResponseWriter: recorder,
	}

	require.NoError(t, step.Execute(context.Background(), reqCtx))

	// The Responses API has no stream_options; force-stream must enable streaming
	// without adding it (usage arrives in the response.completed event).
	require.Equal(t, true, upstreamBody["stream"], "force-stream must send stream:true upstream")
	_, hasOpts := upstreamBody["stream_options"]
	require.False(t, hasOpts, "force-stream must not add stream_options for the Responses API")

	result := recorder.Result()
	require.Equal(t, http.StatusOK, result.StatusCode)
	require.Equal(t, "application/json", result.Header.Get("Content-Type"),
		"client of a non-streaming request must receive JSON, not an event stream")

	respBody, _ := io.ReadAll(result.Body)
	var got map[string]any
	require.NoError(t, json.Unmarshal(respBody, &got), "reassembled reply must be valid JSON")

	var want map[string]any
	require.NoError(t, json.Unmarshal([]byte(completed), &want))
	require.Equal(t, want, got, "the forced reply must equal the pod's non-streaming response object")

	require.InDelta(t, 1.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultForced), 1e-9)
	require.InDelta(t, 0.0, forceStreamGauge(t, reg), 1e-9, "reservation must be released after the reply")
}

func TestForceStream_Messages_ReassemblesToJSON(t *testing.T) {
	// The Anthropic Messages stream: typed events, no stream_options, no [DONE]
	// (ends on message_stop). sseServer appends a trailing [DONE] which the scanner
	// harmlessly breaks on after message_stop already marked the stream terminal.
	frames := []string{
		`{"type":"message_start","message":{"id":"msg_1","model":"claude","role":"assistant","usage":{"input_tokens":5}}}`,
		`{"type":"content_block_start","content_block":{"type":"text","text":""}}`,
		`{"type":"content_block_delta","delta":{"type":"text_delta","text":"Hello"}}`,
		`{"type":"content_block_delta","delta":{"type":"text_delta","text":" world"}}`,
		`{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"input_tokens":5,"output_tokens":2}}`,
		`{"type":"message_stop"}`,
	}
	var upstreamBody map[string]any
	server := sseServer(t, frames, &upstreamBody)
	defer server.Close()

	step, reg := newForceStreamStep(t, server.URL, "1GiB")

	recorder := httptest.NewRecorder()
	reqCtx := &pipeline.RequestContext{
		RequestID:        "req-msg",
		OriginalPath:     reqcommon.PathMessages,
		Model:            "claude",
		Stream:           false,
		KVTransferParams: map[string]any{},
		Body: map[string]any{
			"model":      "claude",
			"stream":     false,
			"max_tokens": 16,
			"messages":   []any{map[string]any{"role": "user", "content": "hi"}},
		},
		ResponseWriter: recorder,
	}

	require.NoError(t, step.Execute(context.Background(), reqCtx))

	// Messages has no stream_options; force-stream enables streaming without it.
	require.Equal(t, true, upstreamBody["stream"], "force-stream must send stream:true upstream")
	_, hasOpts := upstreamBody["stream_options"]
	require.False(t, hasOpts, "force-stream must not add stream_options for the Messages API")

	result := recorder.Result()
	require.Equal(t, http.StatusOK, result.StatusCode)
	require.Equal(t, "application/json", result.Header.Get("Content-Type"))

	var got map[string]any
	respBody, _ := io.ReadAll(result.Body)
	require.NoError(t, json.Unmarshal(respBody, &got), "reassembled reply must be valid JSON")
	require.Equal(t, "msg_1", got["id"])
	require.Equal(t, "message", got["type"])
	require.Equal(t, "assistant", got["role"])
	require.Equal(t, "end_turn", got["stop_reason"])
	block := got["content"].([]any)[0].(map[string]any)
	require.Equal(t, "text", block["type"])
	require.Equal(t, "Hello world", block["text"])
	usage := got["usage"].(map[string]any)
	require.EqualValues(t, 5, usage["input_tokens"])
	require.EqualValues(t, 2, usage["output_tokens"])

	require.InDelta(t, 1.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultForced), 1e-9)
	require.InDelta(t, 0.0, forceStreamGauge(t, reg), 1e-9, "reservation must be released after the reply")
}

// A Messages stream carrying a non-text block (server-side tool_use the request did
// not declare) is detected mid-stream and falls back to the pass-through, which
// preserves the block. Counted fallback_lossy_frame.
func TestForceStream_Messages_NonTextFallsBack(t *testing.T) {
	passthroughReply := `{"id":"msg_1","type":"message","role":"assistant","content":[{"type":"tool_use","id":"t1","name":"get_weather","input":{}}],"stop_reason":"tool_use"}`
	var streams []any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		var parsed map[string]any
		_ = json.Unmarshal(raw, &parsed)
		streams = append(streams, parsed["stream"])
		if parsed["stream"] == true {
			w.Header().Set("Content-Type", "text/event-stream")
			w.WriteHeader(http.StatusOK)
			flusher := w.(http.Flusher)
			fmt.Fprint(w, "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"role\":\"assistant\"}}\n\n")
			fmt.Fprint(w, "data: {\"type\":\"content_block_start\",\"content_block\":{\"type\":\"tool_use\",\"id\":\"t1\",\"name\":\"get_weather\"}}\n\n")
			flusher.Flush()
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(passthroughReply))
	}))
	defer server.Close()

	step, reg := newForceStreamStep(t, server.URL, "1GiB")
	recorder := httptest.NewRecorder()
	reqCtx := &pipeline.RequestContext{
		RequestID:        "req-msg-tool",
		OriginalPath:     reqcommon.PathMessages,
		Model:            "claude",
		Stream:           false,
		KVTransferParams: map[string]any{},
		Body: map[string]any{
			"model": "claude", "stream": false, "max_tokens": 16,
			"messages": []any{map[string]any{"role": "user", "content": "weather?"}},
		},
		ResponseWriter: recorder,
	}

	require.NoError(t, step.Execute(context.Background(), reqCtx), "a non-text block must fall back, not drop silently")
	result := recorder.Result()
	require.Equal(t, http.StatusOK, result.StatusCode)
	body, _ := io.ReadAll(result.Body)
	require.JSONEq(t, passthroughReply, string(body), "the pass-through reply keeps the tool_use block")
	require.Equal(t, []any{true, false}, streams, "a forced attempt (stream:true) then a pass-through (stream:false)")
	require.InDelta(t, 1.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultFallbackLossyFrame), 1e-9)
	require.InDelta(t, 0.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultForced), 1e-9)
	require.InDelta(t, 0.0, forceStreamGauge(t, reg), 1e-9)
}

func TestForceStream_Text_ReassemblesToJSON(t *testing.T) {
	frames := []string{
		`{"id":"t-1","object":"text_completion","model":"llama-3","choices":[{"index":0,"text":"He"}]}`,
		`{"id":"t-1","choices":[{"index":0,"text":"llo","finish_reason":"length"}]}`,
		`{"id":"t-1","choices":[],"usage":{"total_tokens":3}}`,
	}
	server := sseServer(t, frames, nil)
	defer server.Close()

	step, reg := newForceStreamStep(t, server.URL, "1GiB")

	recorder := httptest.NewRecorder()
	reqCtx := &pipeline.RequestContext{
		RequestID:        "req-text",
		OriginalPath:     reqcommon.PathCompletions,
		Model:            "llama-3",
		Stream:           false,
		KVTransferParams: map[string]any{},
		Body:             map[string]any{"model": "llama-3", "stream": false, "max_tokens": 8, "prompt": "Hello"},
		ResponseWriter:   recorder,
	}

	require.NoError(t, step.Execute(context.Background(), reqCtx))

	result := recorder.Result()
	require.Equal(t, "application/json", result.Header.Get("Content-Type"))
	respBody, _ := io.ReadAll(result.Body)
	var got map[string]any
	require.NoError(t, json.Unmarshal(respBody, &got))
	require.Equal(t, "text_completion", got["object"])
	choice := got["choices"].([]any)[0].(map[string]any)
	require.Equal(t, "Hello", choice["text"])
	require.Equal(t, "length", choice["finish_reason"])
	require.InDelta(t, 1.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultForced), 1e-9)
}

func TestForceStream_Generate_ReassemblesToJSON(t *testing.T) {
	// vLLM's tokens-in generate API streams raw token ids: each chunk carries one
	// choices[].token_ids entry under a request_id envelope with no object/id/model,
	// and a trailing choices:[] usage frame closes the stream. The reassembled reply
	// folds the tokens into a request_id envelope with prompt_logprobs and
	// kv_transfer_params null, no object, and the usage block. The request places
	// max_tokens under sampling_params, where OutputTokenLimit reads it for this
	// API; a request with no token limit there still force-streams, against the
	// per-request cap.
	frames := []string{
		`{"request_id":"generate-tokens-g1","choices":[{"index":0,"logprobs":null,"finish_reason":null,"token_ids":[28715]}],"usage":null}`,
		`{"request_id":"generate-tokens-g1","choices":[{"index":0,"logprobs":null,"finish_reason":null,"token_ids":[314]}],"usage":null}`,
		`{"request_id":"generate-tokens-g1","choices":[{"index":0,"logprobs":null,"finish_reason":null,"token_ids":[678]}],"usage":null}`,
		`{"request_id":"generate-tokens-g1","choices":[{"index":0,"logprobs":null,"finish_reason":"length","token_ids":[921]}],"usage":null}`,
		`{"request_id":"generate-tokens-g1","choices":[],"usage":{"prompt_tokens":3,"completion_tokens":4,"total_tokens":7}}`,
	}
	var upstreamBody map[string]any
	server := sseServer(t, frames, &upstreamBody)
	defer server.Close()

	step, reg := newForceStreamStep(t, server.URL, "1GiB")

	recorder := httptest.NewRecorder()
	reqCtx := &pipeline.RequestContext{
		RequestID:        "req-gen",
		OriginalPath:     reqcommon.PathVLLMGenerate,
		Model:            "llama-3",
		Stream:           false,
		KVTransferParams: map[string]any{},
		Body: map[string]any{
			"model":           "llama-3",
			"stream":          false,
			"token_ids":       []any{1, 2, 3},
			"sampling_params": map[string]any{"max_tokens": 8},
		},
		ResponseWriter: recorder,
	}

	require.NoError(t, step.Execute(context.Background(), reqCtx))

	// The sampling_params cap is read, so the request is reservable and forced
	// rather than passed through unchanged.
	require.Equal(t, true, upstreamBody["stream"], "generate with a sampling_params cap must be force-streamed")
	require.Equal(t, map[string]any{"include_usage": true}, upstreamBody["stream_options"],
		"vLLM's generate stream reports usage only when asked")

	result := recorder.Result()
	require.Equal(t, "application/json", result.Header.Get("Content-Type"))
	respBody, _ := io.ReadAll(result.Body)
	var got map[string]any
	require.NoError(t, json.Unmarshal(respBody, &got))

	// The generate reply is token-level: a request_id envelope with prompt_logprobs
	// and kv_transfer_params null, token_ids folded per choice, no object, and the
	// usage block the include_usage frame reports, as vLLM's non-streaming reply has.
	require.Equal(t, "generate-tokens-g1", got["request_id"])
	require.NotContains(t, got, "object")
	require.Contains(t, got, "prompt_logprobs")
	require.Nil(t, got["prompt_logprobs"])
	require.Contains(t, got, "kv_transfer_params")
	require.Nil(t, got["kv_transfer_params"])
	require.Equal(t, map[string]any{"prompt_tokens": float64(3), "completion_tokens": float64(4), "total_tokens": float64(7)}, got["usage"])
	choice := got["choices"].([]any)[0].(map[string]any)
	require.NotContains(t, choice, "routed_experts")
	require.Equal(t, []any{float64(28715), float64(314), float64(678), float64(921)}, choice["token_ids"])
	require.Equal(t, "length", choice["finish_reason"])
	require.InDelta(t, 1.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultForced), 1e-9)
	require.InDelta(t, 0.0, forceStreamGauge(t, reg), 1e-9)
}

func TestForceStream_MultipleChoices(t *testing.T) {
	frames := []string{
		`{"choices":[{"index":0,"delta":{"content":"A1"}},{"index":1,"delta":{"content":"B1"}}]}`,
		`{"choices":[{"index":1,"delta":{"content":"B2"},"finish_reason":"stop"},{"index":0,"delta":{"content":"A2"},"finish_reason":"stop"}]}`,
	}
	server := sseServer(t, frames, nil)
	defer server.Close()

	step, _ := newForceStreamStep(t, server.URL, "1GiB")

	recorder := httptest.NewRecorder()
	reqCtx := &pipeline.RequestContext{
		RequestID:        "req-n",
		OriginalPath:     reqcommon.PathChatCompletions,
		Model:            "llama-3",
		Stream:           false,
		KVTransferParams: map[string]any{},
		Body: map[string]any{
			"model": "llama-3", "stream": false, "max_tokens": 16, "n": 2,
			"messages": []any{map[string]any{"role": "user", "content": "hi"}},
		},
		ResponseWriter: recorder,
	}

	require.NoError(t, step.Execute(context.Background(), reqCtx))

	respBody, _ := io.ReadAll(recorder.Result().Body)
	var got map[string]any
	require.NoError(t, json.Unmarshal(respBody, &got))
	choices := got["choices"].([]any)
	require.Len(t, choices, 2)
	// Choices come out ordered by index regardless of frame interleaving.
	first := choices[0].(map[string]any)
	second := choices[1].(map[string]any)
	require.Equal(t, float64(0), first["index"])
	require.Equal(t, "A1A2", first["message"].(map[string]any)["content"])
	require.Equal(t, float64(1), second["index"])
	require.Equal(t, "B1B2", second["message"].(map[string]any)["content"])
}

// TestForceStream_ChatBothTokenLimits_ReservesForCompletionTokens verifies a chat
// n:2 request carrying both max_tokens (16) and max_completion_tokens (4000) is
// reserved against max_completion_tokens, the limit the engine honors. The
// streamed content is sized to exceed a 16-token reservation (about 3 KiB for n:2)
// and fit a 4000-token one (about 128 KiB), so the request force-streams instead
// of tripping the ceiling.
func TestForceStream_ChatBothTokenLimits_ReservesForCompletionTokens(t *testing.T) {
	// About 2 KiB of content per choice: more than a 16-token reservation holds
	// for the two choices combined, less than a 4000-token one.
	chunk := strings.Repeat("x", 2048)
	frames := []string{
		fmt.Sprintf(`{"id":"c","model":"llama-3","choices":[{"index":0,"delta":{"role":"assistant","content":%q}},{"index":1,"delta":{"role":"assistant","content":%q}}]}`, chunk, chunk),
		`{"choices":[{"index":0,"delta":{},"finish_reason":"stop"},{"index":1,"delta":{},"finish_reason":"stop"}]}`,
	}
	server := sseServer(t, frames, nil)
	defer server.Close()

	step, reg := newForceStreamStep(t, server.URL, "1GiB")

	recorder := httptest.NewRecorder()
	reqCtx := &pipeline.RequestContext{
		RequestID:        "req-both-limits",
		OriginalPath:     reqcommon.PathChatCompletions,
		Model:            "llama-3",
		Stream:           false,
		KVTransferParams: map[string]any{},
		Body: map[string]any{
			"model": "llama-3", "stream": false, "n": 2,
			"max_tokens":            16,
			"max_completion_tokens": 4000,
			"messages":              []any{map[string]any{"role": "user", "content": "hi"}},
		},
		ResponseWriter: recorder,
	}

	require.NoError(t, step.Execute(context.Background(), reqCtx),
		"reserving for max_completion_tokens must let the reply through, not 5xx at the ceiling")
	result := recorder.Result()
	require.Equal(t, http.StatusOK, result.StatusCode)
	require.Equal(t, "application/json", result.Header.Get("Content-Type"))

	var got map[string]any
	respBody, _ := io.ReadAll(result.Body)
	require.NoError(t, json.Unmarshal(respBody, &got), "the full reply is returned as one JSON")
	require.Len(t, got["choices"].([]any), 2)
	require.InDelta(t, 1.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultForced), 1e-9)
	require.InDelta(t, 0.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultErrorCeiling), 1e-9,
		"the conforming request must not hit the ceiling")
	require.InDelta(t, 0.0, forceStreamGauge(t, reg), 1e-9, "reservation released after the reply")
}

func TestForceStream_FallbackBudget(t *testing.T) {
	var upstreamBody map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(raw, &upstreamBody)
		_ = json.NewEncoder(w).Encode(map[string]any{"choices": []map[string]any{{"message": map[string]any{"content": "ok"}}}})
	}))
	defer server.Close()

	// Size the budget to exactly one request's reservation, then pre-reserve all
	// of it so the request under test cannot fit and must fall back.
	reqCtx := &pipeline.RequestContext{
		RequestID:        "req-fb",
		OriginalPath:     reqcommon.PathVLLMGenerate,
		Model:            "llama-3",
		Stream:           false,
		KVTransferParams: map[string]any{},
		Body: map[string]any{
			"model": "llama-3", "stream": false,
			"token_ids":       []any{1, 2, 3},
			"sampling_params": map[string]any{"max_tokens": 10},
		},
		ResponseWriter: httptest.NewRecorder(),
	}

	sizing, _ := newForceStreamStep(t, server.URL, "1GiB")
	reserved, ok := sizing.budget.estimateReservation(reqCtx)
	require.True(t, ok)
	// Build the real step with the budget pinned to one reservation, then claim
	// all of it so the request under test cannot fit.
	step, reg := newForceStreamStep(t, server.URL, strconv.FormatInt(reserved, 10))
	require.True(t, step.budget.tryReserve(DecodeStepName, reserved), "pre-reserve the whole budget")
	require.InDelta(t, float64(reserved), forceStreamGauge(t, reg), 1e-9, "the gauge reports the live reservation")

	require.NoError(t, step.Execute(context.Background(), reqCtx))

	require.Equal(t, false, upstreamBody["stream"], "fallback must send the client's non-streaming body unchanged")
	require.InDelta(t, 1.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultFallbackBudget), 1e-9)
	require.InDelta(t, 0.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultForced), 1e-9)

	step.budget.release(DecodeStepName, reserved)
	require.InDelta(t, 0.0, forceStreamGauge(t, reg), 1e-9, "the gauge drops by the released reservation")
}

// TestForceStream_NoTokenLimit_Forced verifies a request with no declared output
// token limit is still force-streamed: it reserves the whole per-request cap (most
// chat clients send no max_tokens, so refusing them would leave the common case
// unforced) and the per-request ceiling bounds the reply.
func TestForceStream_NoTokenLimit_Forced(t *testing.T) {
	frames := []string{
		`{"id":"c","model":"llama-3","choices":[{"index":0,"delta":{"role":"assistant","content":"ok"}}]}`,
		`{"id":"c","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}`,
	}
	var upstreamBody map[string]any
	server := sseServer(t, frames, &upstreamBody)
	defer server.Close()

	step, reg := newForceStreamStep(t, server.URL, "1GiB")

	recorder := httptest.NewRecorder()
	reqCtx := &pipeline.RequestContext{
		RequestID:        "req-nolimit",
		OriginalPath:     reqcommon.PathChatCompletions,
		Model:            "llama-3",
		Stream:           false,
		KVTransferParams: map[string]any{},
		Body: map[string]any{
			"model": "llama-3", "stream": false,
			"messages": []any{map[string]any{"role": "user", "content": "hi"}},
		},
		ResponseWriter: recorder,
	}

	require.NoError(t, step.Execute(context.Background(), reqCtx))

	require.Equal(t, true, upstreamBody["stream"], "a request without a token limit is still force-streamed")
	require.Equal(t, "application/json", recorder.Result().Header.Get("Content-Type"))
	require.InDelta(t, 1.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultForced), 1e-9)
	require.InDelta(t, 0.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultFallbackUnbounded), 1e-9)
	require.InDelta(t, 0.0, forceStreamGauge(t, reg), 1e-9, "reservation released after the reply")
}

// TestEstimateReservation_NoTokenLimitGuardsN verifies a request with no declared
// token limit is still refused when its n would exceed what the per-request cap
// can hold at the per-choice envelope overhead. Each choice the reassembler keeps
// costs that overhead, so a huge n with no max_tokens must take the pass-through
// rather than reserve the flat cap.
func TestEstimateReservation_NoTokenLimitGuardsN(t *testing.T) {
	b := newForceStreamBudget(1<<30, 256<<10)
	limit := (int64(256<<10) - forceStreamBaseOverheadBytes) / forceStreamPerChoiceOverheadBytes
	for _, tc := range []struct {
		name   string
		n      any
		wantOK bool
	}{
		{"n absent", nil, true},
		{"n at the limit", float64(limit), true},
		{"n past the limit", float64(limit + 1), false},
		{"huge n", float64(100000000), false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			body := map[string]any{"prompt": "hi"}
			if tc.n != nil {
				body["n"] = tc.n
			}
			reserved, ok := b.estimateReservation(&pipeline.RequestContext{OriginalPath: reqcommon.PathCompletions, Body: body})
			require.Equal(t, tc.wantOK, ok)
			if ok {
				require.EqualValues(t, 256<<10, reserved, "a request with no token limit reserves the whole cap")
			}
		})
	}
}

// TestForceStream_LossyRequest_PassThrough verifies that a chat or text request
// whose reply could carry fields the reassembler drops (tool/function calls or
// logprobs) is not force-streamed: it takes the pass-through unchanged and is
// counted as fallback_unsupported.
func TestForceStream_LossyRequest_PassThrough(t *testing.T) {
	cases := []struct {
		name  string
		path  string
		extra map[string]any
	}{
		{"chat tools", reqcommon.PathChatCompletions, map[string]any{"tools": []any{map[string]any{"type": "function"}}}},
		{"chat functions", reqcommon.PathChatCompletions, map[string]any{"functions": []any{map[string]any{"name": "f"}}}},
		{"chat logprobs", reqcommon.PathChatCompletions, map[string]any{"logprobs": true}},
		{"completions logprobs", reqcommon.PathCompletions, map[string]any{"logprobs": 5}},
		{"chat enable_thinking", reqcommon.PathChatCompletions, map[string]any{"chat_template_kwargs": map[string]any{"enable_thinking": true}}},
		{"chat thinking", reqcommon.PathChatCompletions, map[string]any{"chat_template_kwargs": map[string]any{"thinking": true}}},
		{"chat reasoning_effort", reqcommon.PathChatCompletions, map[string]any{"reasoning_effort": "high"}},
		{"generate_output_mode_text", reqcommon.PathVLLMGenerate, map[string]any{"output_mode": "text"}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var upstreamBody map[string]any
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				raw, _ := io.ReadAll(r.Body)
				_ = json.Unmarshal(raw, &upstreamBody)
				_ = json.NewEncoder(w).Encode(map[string]any{"choices": []map[string]any{{"message": map[string]any{"content": "ok"}}}})
			}))
			defer server.Close()

			step, reg := newForceStreamStep(t, server.URL, "1GiB")
			body := map[string]any{"model": "llama-3", "stream": false, "max_tokens": 16}
			for k, v := range tc.extra {
				body[k] = v
			}
			if tc.path == reqcommon.PathChatCompletions {
				body["messages"] = []any{map[string]any{"role": "user", "content": "hi"}}
			} else {
				body["prompt"] = "hi"
			}
			reqCtx := &pipeline.RequestContext{
				RequestID:        "req-lossy",
				OriginalPath:     tc.path,
				Model:            "llama-3",
				Stream:           false,
				KVTransferParams: map[string]any{},
				Body:             body,
				ResponseWriter:   httptest.NewRecorder(),
			}
			require.NoError(t, step.Execute(context.Background(), reqCtx))

			require.Equal(t, false, upstreamBody["stream"], "a lossy request must pass through with its non-streaming body unchanged")
			require.InDelta(t, 1.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultFallbackUnsupported), 1e-9)
			require.InDelta(t, 0.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultForced), 1e-9)
		})
	}
}

// TestForceStream_ServerDefaultReasoning_FallsBack covers the frame-level lossy
// gate: a plain chat request (no tools, no reasoning signal) whose pod streams
// reasoning by default. forceStreamLossy cannot see this in the request, so
// the forced attempt starts, detects the unfoldable delta mid-stream, and falls back
// to the pass-through, which preserves reasoning. Counted fallback_lossy_frame.
func TestForceStream_ServerDefaultReasoning_FallsBack(t *testing.T) {
	passthroughReply := `{"id":"c","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"Paris","reasoning":"let me think"}}]}`
	var streams []any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		var parsed map[string]any
		_ = json.Unmarshal(raw, &parsed)
		streams = append(streams, parsed["stream"])
		if parsed["stream"] == true {
			w.Header().Set("Content-Type", "text/event-stream")
			w.WriteHeader(http.StatusOK)
			flusher := w.(http.Flusher)
			// vLLM emits reasoning before content; the first reasoning delta flags the
			// reply lossy before anything is written to the client.
			fmt.Fprint(w, "data: {\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"}}]}\n\n")
			fmt.Fprint(w, "data: {\"choices\":[{\"index\":0,\"delta\":{\"reasoning\":\"let me think\"}}]}\n\n")
			flusher.Flush()
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(passthroughReply))
	}))
	defer server.Close()

	step, reg := newForceStreamStep(t, server.URL, "1GiB")
	recorder := httptest.NewRecorder()
	reqCtx := &pipeline.RequestContext{
		RequestID:        "req-reasoning",
		OriginalPath:     reqcommon.PathChatCompletions,
		Model:            "llama-3",
		Stream:           false,
		KVTransferParams: map[string]any{},
		Body: map[string]any{
			"model": "llama-3", "stream": false,
			"messages": []any{map[string]any{"role": "user", "content": "hi"}},
		},
		ResponseWriter: recorder,
	}

	require.NoError(t, step.Execute(context.Background(), reqCtx), "a server-default lossy field must fall back, not drop silently")
	result := recorder.Result()
	require.Equal(t, http.StatusOK, result.StatusCode)
	body, _ := io.ReadAll(result.Body)
	require.JSONEq(t, passthroughReply, string(body), "the pass-through reply keeps reasoning")
	require.Equal(t, []any{true, false}, streams, "a forced attempt (stream:true) then a pass-through (stream:false)")
	require.InDelta(t, 1.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultFallbackLossyFrame), 1e-9)
	require.InDelta(t, 0.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultForced), 1e-9)
	require.InDelta(t, 0.0, forceStreamGauge(t, reg), 1e-9, "reservation released after the fallback")
}

func TestForceStream_UpstreamError_ForwardsVerbatim(t *testing.T) {
	for _, tc := range []struct {
		name   string
		status int
		body   string
	}{
		{name: "bad_request", status: http.StatusBadRequest, body: `{"error":"boom"}`},
		{name: "service_unavailable", status: http.StatusServiceUnavailable, body: `{"error":"boom"}`},
		{name: "empty_too_many_requests", status: http.StatusTooManyRequests},
	} {
		t.Run(tc.name, func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(tc.status)
				_, _ = w.Write([]byte(tc.body))
			}))
			defer server.Close()

			step, reg := newForceStreamStep(t, server.URL, "1GiB")

			recorder := httptest.NewRecorder()
			reqCtx := &pipeline.RequestContext{
				RequestID:        "req-err",
				OriginalPath:     reqcommon.PathChatCompletions,
				Model:            "llama-3",
				Stream:           false,
				KVTransferParams: map[string]any{},
				Body: map[string]any{
					"model": "llama-3", "stream": false, "max_tokens": 16,
					"messages": []any{map[string]any{"role": "user", "content": "hi"}},
				},
				ResponseWriter: recorder,
			}

			err := step.Execute(context.Background(), reqCtx)
			var streamed *pipeline.UpstreamStreamedError
			require.True(t, errors.As(err, &streamed), "an upstream error with a written body must report UpstreamStreamedError")
			require.Equal(t, tc.status, streamed.StatusCode)

			result := recorder.Result()
			require.Equal(t, tc.status, result.StatusCode)
			respBody, _ := io.ReadAll(result.Body)
			require.Equal(t, tc.body, string(respBody), "upstream error body must forward verbatim")
			// A written error must not be double-counted as a forced success; it is
			// attributed to the upstream-error outcome instead.
			require.InDelta(t, 0.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultForced), 1e-9)
			require.InDelta(t, 1.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultErrorUpstream), 1e-9)
			require.InDelta(t, 0.0, forceStreamGauge(t, reg), 1e-9)
		})
	}
}

func TestForceStream_EmptyUpstream5xxAnswersAPIError(t *testing.T) {
	for _, tc := range []struct {
		name     string
		message  string
		upstream int
		want     int
	}{
		{name: "internal_server_error", upstream: http.StatusInternalServerError, want: http.StatusBadGateway, message: "internal error"},
		{name: "service_unavailable", upstream: http.StatusServiceUnavailable, want: http.StatusServiceUnavailable, message: "decode service unavailable"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				w.WriteHeader(tc.upstream)
			}))
			defer server.Close()

			step, reg := newForceStreamStep(t, server.URL, "1GiB")
			recorder := httptest.NewRecorder()
			reqCtx := &pipeline.RequestContext{
				RequestID:        "req-err",
				OriginalPath:     reqcommon.PathChatCompletions,
				Model:            "llama-3",
				KVTransferParams: map[string]any{},
				Body: map[string]any{
					"model": "llama-3", "stream": false, "max_tokens": 16,
					"messages": []any{map[string]any{"role": "user", "content": "hi"}},
				},
				ResponseWriter: recorder,
			}

			err := step.Execute(t.Context(), reqCtx)
			var streamed *pipeline.UpstreamStreamedError
			require.ErrorAs(t, err, &streamed)
			require.Equal(t, tc.upstream, streamed.StatusCode)
			require.Equal(t, tc.want, recorder.Code)
			require.JSONEq(t, fmt.Sprintf(`{"error":{"message":"%s (request_id: req-err)","type":"server_error","code":%d}}`, tc.message, tc.want), recorder.Body.String())
			require.InDelta(t, 1.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultErrorUpstream), 1e-9)
		})
	}
}

func TestForceStream_TransportError(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) {}))
	serverURL := server.URL
	server.Close()

	step, reg := newForceStreamStep(t, serverURL, "1GiB")

	recorder := httptest.NewRecorder()
	reqCtx := &pipeline.RequestContext{
		RequestID:        "req-transport",
		OriginalPath:     reqcommon.PathChatCompletions,
		Model:            "llama-3",
		Stream:           false,
		KVTransferParams: map[string]any{},
		Body: map[string]any{
			"model": "llama-3", "stream": false, "max_tokens": 16,
			"messages": []any{map[string]any{"role": "user", "content": "hi"}},
		},
		ResponseWriter: recorder,
	}

	err := step.Execute(context.Background(), reqCtx)
	require.Error(t, err)
	var streamed *pipeline.UpstreamStreamedError
	require.False(t, errors.As(err, &streamed),
		"a transport failure writes nothing, so it must return a plain error for a clean 502")
	require.Equal(t, coordmetrics.ErrorCodeUpstreamTransport, coordmetrics.ClassifyErrorCode(err, pipeline.ClassifyOpts),
		"an unreachable upstream is classified like the pass-through's")

	require.Equal(t, 0, recorder.Body.Len(), "nothing may be written to the client on a transport failure")
	require.InDelta(t, 1.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultErrorTransport), 1e-9)
	require.InDelta(t, 0.0, forceStreamGauge(t, reg), 1e-9)
}

// A 5xx whose body read fails before any byte is a transport failure: nothing
// is written, so the server answers a clean 502.
func TestForceStream_Upstream5xxBodyReadFailureIsTransportError(t *testing.T) {
	// The reply declares a body and the connection closes before any of it.
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		conn, _, err := w.(http.Hijacker).Hijack()
		if err != nil {
			return
		}
		_, _ = conn.Write([]byte("HTTP/1.1 500 Internal Server Error\r\nContent-Length: 10\r\n\r\n"))
		_ = conn.Close()
	}))
	defer server.Close()

	step, reg := newForceStreamStep(t, server.URL, "1GiB")
	recorder := httptest.NewRecorder()
	reqCtx := &pipeline.RequestContext{
		RequestID:        "req-err",
		OriginalPath:     reqcommon.PathChatCompletions,
		Model:            "llama-3",
		KVTransferParams: map[string]any{},
		Body: map[string]any{
			"model": "llama-3", "stream": false, "max_tokens": 16,
			"messages": []any{map[string]any{"role": "user", "content": "hi"}},
		},
		ResponseWriter: recorder,
	}

	err := step.Execute(t.Context(), reqCtx)
	var streamed *pipeline.UpstreamStreamedError
	require.False(t, errors.As(err, &streamed))
	require.Equal(t, coordmetrics.ErrorCodeUpstreamTransport, coordmetrics.ClassifyErrorCode(err, pipeline.ClassifyOpts))
	require.Equal(t, 0, recorder.Body.Len())
	require.InDelta(t, 1.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultErrorTransport), 1e-9)
	require.InDelta(t, 0.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultErrorUpstream), 1e-9)
}

// TestForceStream_ClientCancelBeforeHeaders covers a client that leaves before
// the upstream answers. The failed round trip is the cancellation, not a
// transport fault, so no force-stream outcome is recorded.
func TestForceStream_ClientCancelBeforeHeaders(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	// The upstream never answers; release lets server.Close finish.
	release := make(chan struct{})
	server := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) {
		cancel()
		<-release
	}))
	defer server.Close()
	defer close(release)

	step, reg := newForceStreamStep(t, server.URL, "1GiB")

	recorder := httptest.NewRecorder()
	reqCtx := &pipeline.RequestContext{
		RequestID:        "req-cancel-headers",
		OriginalPath:     reqcommon.PathChatCompletions,
		Model:            "llama-3",
		Stream:           false,
		KVTransferParams: map[string]any{},
		Body: map[string]any{
			"model": "llama-3", "stream": false, "max_tokens": 16,
			"messages": []any{map[string]any{"role": "user", "content": "hi"}},
		},
		ResponseWriter: recorder,
	}

	err := step.Execute(ctx, reqCtx)
	require.ErrorIs(t, err, context.Canceled)
	require.True(t, pipeline.IsClientCancellation(ctx, err))
	require.Equal(t, 0, recorder.Body.Len())
	require.InDelta(t, 0.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultErrorTransport), 1e-9,
		"a client cancel is not an upstream transport failure")
	require.InDelta(t, 0.0, forceStreamGauge(t, reg), 1e-9)
}

// TestForceStream_FallbackThenCancelRecordsNoOutcome covers a client that leaves
// before the worker answers a fallback's pass-through: no force-stream outcome is
// recorded.
func TestForceStream_FallbackThenCancelRecordsNoOutcome(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	// The pass-through never answers; release lets server.Close finish.
	release := make(chan struct{})
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		var parsed map[string]any
		_ = json.Unmarshal(raw, &parsed)
		if parsed["stream"] == true {
			w.Header().Set("Content-Type", "text/event-stream")
			fmt.Fprint(w, "data: not-json\n\n")
			return
		}
		cancel()
		<-release
	}))
	defer server.Close()
	defer close(release)

	step, reg := newForceStreamStep(t, server.URL, "1GiB")
	reqCtx := &pipeline.RequestContext{
		RequestID:        "req-fallback-cancel",
		OriginalPath:     reqcommon.PathChatCompletions,
		Model:            "llama-3",
		KVTransferParams: map[string]any{},
		Body: map[string]any{
			"model": "llama-3", "stream": false, "max_tokens": 16,
			"messages": []any{map[string]any{"role": "user", "content": "hi"}},
		},
		ResponseWriter: httptest.NewRecorder(),
	}

	err := step.Execute(ctx, reqCtx)
	require.ErrorIs(t, err, context.Canceled)
	require.InDelta(t, 0.0, counterValue(t, reg, forceStreamTotalMetric, nil), 1e-9)
	require.InDelta(t, 0.0, forceStreamGauge(t, reg), 1e-9)
}

// TestForceStream_Buffered_UpstreamError covers the buffered path's upstream-error
// accounting: a generate request (n=1 generate takes the buffered path) whose
// upstream returns a 5xx is forwarded verbatim and counted as error_upstream.
func TestForceStream_Buffered_UpstreamError(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusServiceUnavailable)
		_, _ = w.Write([]byte(`{"error":"boom"}`))
	}))
	defer server.Close()

	step, reg := newForceStreamStep(t, server.URL, "1GiB")
	recorder := httptest.NewRecorder()
	reqCtx := &pipeline.RequestContext{
		RequestID:        "req-gen-err",
		OriginalPath:     reqcommon.PathVLLMGenerate,
		Model:            "llama-3",
		Stream:           false,
		KVTransferParams: map[string]any{},
		Body: map[string]any{
			"model": "llama-3", "stream": false,
			"token_ids":       []any{1},
			"sampling_params": map[string]any{"max_tokens": 8},
		},
		ResponseWriter: recorder,
	}

	err := step.Execute(context.Background(), reqCtx)
	var streamed *pipeline.UpstreamStreamedError
	require.True(t, errors.As(err, &streamed), "an upstream error with a written body reports UpstreamStreamedError")
	require.Equal(t, http.StatusServiceUnavailable, recorder.Result().StatusCode)
	require.InDelta(t, 1.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultErrorUpstream), 1e-9)
	require.InDelta(t, 0.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultForced), 1e-9)
	require.InDelta(t, 0.0, forceStreamGauge(t, reg), 1e-9, "reservation released after an upstream error")
}

// TestForceStream_Buffered_TransportError covers the buffered path's transport
// accounting: a generate request whose upstream never responds is counted as
// error_transport, with nothing written and the reservation released.
func TestForceStream_Buffered_TransportError(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) {}))
	serverURL := server.URL
	server.Close()

	step, reg := newForceStreamStep(t, serverURL, "1GiB")
	recorder := httptest.NewRecorder()
	reqCtx := &pipeline.RequestContext{
		RequestID:        "req-gen-transport",
		OriginalPath:     reqcommon.PathVLLMGenerate,
		Model:            "llama-3",
		Stream:           false,
		KVTransferParams: map[string]any{},
		Body: map[string]any{
			"model": "llama-3", "stream": false,
			"token_ids":       []any{1},
			"sampling_params": map[string]any{"max_tokens": 8},
		},
		ResponseWriter: recorder,
	}

	err := step.Execute(context.Background(), reqCtx)
	require.Error(t, err)
	var streamed *pipeline.UpstreamStreamedError
	require.False(t, errors.As(err, &streamed), "a transport failure writes nothing, so it is a plain error")
	require.Equal(t, 0, recorder.Body.Len(), "nothing may be written on a transport failure")
	require.InDelta(t, 1.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultErrorTransport), 1e-9)
	require.InDelta(t, 0.0, forceStreamGauge(t, reg), 1e-9, "reservation released after a transport error")
}

// TestForceStream_CeilingAbort_FallsBack verifies that a buffered reply exceeding
// its reservation (usually a short per-token byte estimate, not a pod ignoring the
// limit) falls back to the pass-through rather than failing a conforming reply.
// Nothing reached the client, so the request is re-sent non-forced; the outcome
// keeps the error_ceiling label for alerting on the estimate shortfall.
func TestForceStream_CeilingAbort_FallsBack(t *testing.T) {
	passthroughReply := `{"request_id":"g","choices":[{"index":0,"token_ids":[1,2,3]}]}`
	var streams []any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		var parsed map[string]any
		_ = json.Unmarshal(raw, &parsed)
		streams = append(streams, parsed["stream"])
		if parsed["stream"] == true {
			// max_tokens=1 reserves a small ceiling; stream token_ids well past it to
			// trip the abort before anything reaches the client.
			w.Header().Set("Content-Type", "text/event-stream")
			w.WriteHeader(http.StatusOK)
			flusher := w.(http.Flusher)
			for i := 0; i < 100; i++ {
				fmt.Fprint(w, "data: {\"request_id\":\"g\",\"choices\":[{\"index\":0,\"token_ids\":[1,2,3,4,5,6,7,8,9,10]}],\"usage\":null}\n\n")
			}
			flusher.Flush()
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(passthroughReply))
	}))
	defer server.Close()

	step, reg := newForceStreamStep(t, server.URL, "4KiB")

	recorder := httptest.NewRecorder()
	reqCtx := &pipeline.RequestContext{
		RequestID:        "req-ceiling",
		OriginalPath:     reqcommon.PathVLLMGenerate,
		Model:            "llama-3",
		Stream:           false,
		KVTransferParams: map[string]any{},
		Body: map[string]any{
			"model": "llama-3", "stream": false,
			"token_ids":       []any{1},
			"sampling_params": map[string]any{"max_tokens": 1},
		},
		ResponseWriter: recorder,
	}

	require.NoError(t, step.Execute(context.Background(), reqCtx), "a ceiling abort must fall back, not 5xx")
	result := recorder.Result()
	require.Equal(t, http.StatusOK, result.StatusCode, "the client gets the pass-through reply, not a 5xx")
	body, _ := io.ReadAll(result.Body)
	require.JSONEq(t, passthroughReply, string(body))
	require.Equal(t, []any{true, false}, streams, "a forced attempt (stream:true) then a pass-through (stream:false)")
	require.InDelta(t, 1.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultErrorCeiling), 1e-9)
	require.InDelta(t, 0.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultForced), 1e-9)
	require.InDelta(t, 0.0, forceStreamGauge(t, reg), 1e-9, "reservation released after the fallback")
}

// TestForceStream_CeilingSpentHandoff_Recomputes verifies a ceiling abort on a
// NIXL path whose block handoff the forced attempt already consumed falls back
// without replaying it: the pass-through drops the handoff and the decode pod
// recomputes the prompt.
func TestForceStream_CeilingSpentHandoff_Recomputes(t *testing.T) {
	const passthroughReply = `{"request_id":"g","choices":[{"index":0,"token_ids":[1]}]}`
	// Stream token_ids well past the small reservation to trip the ceiling.
	var forced strings.Builder
	for i := 0; i < 100; i++ {
		forced.WriteString("data: {\"request_id\":\"g\",\"choices\":[{\"index\":0,\"token_ids\":[1,2,3,4,5,6,7,8,9,10]}],\"usage\":null}\n\n")
	}
	var calls []spentHandoffCall
	server := spentHandoffServer(t, forced.String(), passthroughReply, &calls)
	defer server.Close()

	reg := prometheus.NewRegistry()
	require.NoError(t, coordmetrics.Register(reg))
	coordmetrics.Reset()
	gwClient := gateway.New(config.GatewayConfig{Address: server.URL})
	step, err := newForcedDecodeStep(t, gwClient, "4KiB", "4KiB", map[string]any{ParamKVConnector: kv.NIXL})
	require.NoError(t, err)

	recorder := httptest.NewRecorder()
	reqCtx := &pipeline.RequestContext{
		RequestID:    "req-ceiling-spent",
		OriginalPath: reqcommon.PathVLLMGenerate,
		Model:        "llama-3",
		Stream:       false,
		KVTransferParams: map[string]any{
			reqcommon.FieldRemoteBlockIDs: []any{1, 2},
			reqcommon.FieldRemoteEngineID: "prefill-pod-a",
		},
		Body: map[string]any{
			"model": "llama-3", "stream": false,
			"token_ids":       []any{1},
			"sampling_params": map[string]any{"max_tokens": 1},
		},
		ResponseWriter: recorder,
	}

	require.NoError(t, step.(*DecodeStep).Execute(context.Background(), reqCtx))
	requireRecomputed(t, calls)
	body, _ := io.ReadAll(recorder.Result().Body)
	require.JSONEq(t, passthroughReply, string(body))
	require.InDelta(t, 1.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultErrorCeiling), 1e-9)
	require.InDelta(t, 0.0, forceStreamGauge(t, reg), 1e-9, "reservation released after the fallback")
}

// TestForceStream_MalformedFrame_BufferedPath verifies that an unreadable 200
// stream on the buffered path falls back to the pass-through rather than failing:
// the forced (stream:true) attempt gets unparsable SSE, so nothing reaches the
// client and the request is re-sent non-forced, which the pod serves normally.
// Generate takes the buffered path. The outcome is counted fallback_unreadable.
func TestForceStream_MalformedFrame_BufferedPath(t *testing.T) {
	passthroughReply := `{"request_id":"g","choices":[{"index":0,"token_ids":[1,2,3]}]}`
	var streams []any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		var parsed map[string]any
		_ = json.Unmarshal(raw, &parsed)
		streams = append(streams, parsed["stream"])
		if parsed["stream"] == true {
			w.Header().Set("Content-Type", "text/event-stream")
			w.WriteHeader(http.StatusOK)
			flusher := w.(http.Flusher)
			fmt.Fprint(w, "data: not-json\n\n")
			flusher.Flush()
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(passthroughReply))
	}))
	defer server.Close()

	step, reg := newForceStreamStep(t, server.URL, "1GiB")

	recorder := httptest.NewRecorder()
	reqCtx := &pipeline.RequestContext{
		RequestID:        "req-badframe",
		OriginalPath:     reqcommon.PathVLLMGenerate,
		Model:            "llama-3",
		Stream:           false,
		KVTransferParams: map[string]any{},
		Body: map[string]any{
			"model": "llama-3", "stream": false,
			"token_ids":       []any{1},
			"sampling_params": map[string]any{"max_tokens": 8},
		},
		ResponseWriter: recorder,
	}

	require.NoError(t, step.Execute(context.Background(), reqCtx), "an unreadable stream must fall back, not error")
	result := recorder.Result()
	require.Equal(t, http.StatusOK, result.StatusCode, "the client gets the pass-through reply, not a 5xx")
	body, _ := io.ReadAll(result.Body)
	require.JSONEq(t, passthroughReply, string(body))
	require.Equal(t, []any{true, false}, streams, "a forced attempt (stream:true) then a pass-through (stream:false)")
	require.InDelta(t, 1.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultFallbackUnreadable), 1e-9)
	require.InDelta(t, 0.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultForced), 1e-9)
	require.InDelta(t, 0.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultErrorUpstream), 1e-9)
	require.InDelta(t, 0.0, forceStreamGauge(t, reg), 1e-9, "reservation released after the fallback")
}

// spentHandoffCall records one upstream call of a spent-handoff test: whether it
// asked to stream, and the kv_transfer_params it carried.
type spentHandoffCall struct {
	stream   any
	kvParams any
	hasKV    bool
}

// spentHandoffServer fails the forced (stream:true) attempt with forcedStream and
// answers the pass-through with passthroughReply, recording every call.
func spentHandoffServer(t *testing.T, forcedStream, passthroughReply string, calls *[]spentHandoffCall) *httptest.Server {
	t.Helper()
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		var parsed map[string]any
		_ = json.Unmarshal(raw, &parsed)
		kvParams, hasKV := parsed[reqcommon.FieldKVTransferParams]
		*calls = append(*calls, spentHandoffCall{stream: parsed["stream"], kvParams: kvParams, hasKV: hasKV})
		if parsed["stream"] == true {
			w.Header().Set("Content-Type", "text/event-stream")
			w.WriteHeader(http.StatusOK)
			fmt.Fprint(w, forcedStream)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(passthroughReply))
	}))
}

// requireRecomputed asserts a spent-handoff request was served by a pass-through
// that dropped the handoff: the forced attempt carried the block ids, the second
// call carried no kv_transfer_params, so the decode pod recomputed the prompt.
func requireRecomputed(t *testing.T, calls []spentHandoffCall) {
	t.Helper()
	require.Len(t, calls, 2, "a forced attempt, then one recompute pass-through")
	require.Equal(t, true, calls[0].stream)
	require.True(t, calls[0].hasKV, "the forced attempt carries the handoff")
	require.Equal(t, false, calls[1].stream)
	require.False(t, calls[1].hasKV, "the recompute pass-through must not replay the spent handoff, got %v", calls[1].kvParams)
}

// TestForceStream_SpentHandoff_Recomputes verifies that when the forced attempt
// fails after the upstream 200 and the request carries a one-shot P2P block
// handoff (remote_block_ids, the NIXL path), the fallback does not replay it: the
// pass-through drops kv_transfer_params, so the decode pod recomputes the prompt,
// and the client gets a correct reply. A shared-storage request (do_remote_prefill
// but no block ids) keeps its params on the fallback, covered by
// TestForceStream_SharedStorage_FallbackKeepsKVParams.
func TestForceStream_SpentHandoff_Recomputes(t *testing.T) {
	const passthroughReply = `{"request_id":"g","choices":[{"index":0,"token_ids":[1,2,3]}]}`
	var calls []spentHandoffCall
	server := spentHandoffServer(t, "data: not-json\n\n", passthroughReply, &calls)
	defer server.Close()

	reg := prometheus.NewRegistry()
	require.NoError(t, coordmetrics.Register(reg))
	coordmetrics.Reset()
	gwClient := gateway.New(config.GatewayConfig{Address: server.URL})
	step, err := newForcedDecodeStep(t, gwClient, "1GiB", "1GiB", map[string]any{ParamKVConnector: kv.NIXL})
	require.NoError(t, err)

	recorder := httptest.NewRecorder()
	reqCtx := &pipeline.RequestContext{
		RequestID:    "req-spent-handoff",
		OriginalPath: reqcommon.PathVLLMGenerate,
		Model:        "llama-3",
		Stream:       false,
		// The prefiller streamed these blocks to this decode pod; NIXL frees them
		// once pulled, so a replay is unsafe.
		KVTransferParams: map[string]any{
			reqcommon.FieldRemoteBlockIDs: []any{1, 2},
			reqcommon.FieldRemoteEngineID: "prefill-pod-a",
		},
		Body: map[string]any{
			"model": "llama-3", "stream": false,
			"token_ids":       []any{1},
			"sampling_params": map[string]any{"max_tokens": 8},
		},
		ResponseWriter: recorder,
	}

	require.NoError(t, step.(*DecodeStep).Execute(context.Background(), reqCtx))
	requireRecomputed(t, calls)
	require.Equal(t, http.StatusOK, recorder.Result().StatusCode)
	body, _ := io.ReadAll(recorder.Result().Body)
	require.JSONEq(t, passthroughReply, string(body))
	require.InDelta(t, 1.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultFallbackUnreadable), 1e-9)
	require.InDelta(t, 0.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultForced), 1e-9)
	require.InDelta(t, 0.0, forceStreamGauge(t, reg), 1e-9, "reservation released after the fallback")
}

// TestForceStream_SpentHandoff_KeepsPromptTokenIDs verifies that a chat request
// forwarding the rendered IDs keeps them on the recompute pass-through: the
// fallback drops only the spent handoff, so the decode pod still skips rendering.
func TestForceStream_SpentHandoff_KeepsPromptTokenIDs(t *testing.T) {
	const passthroughReply = `{"id":"c","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"hi"},"finish_reason":"stop"}]}`
	var calls []spentHandoffCall
	server := spentHandoffServer(t, "data: not-json\n\n", passthroughReply, &calls)
	defer server.Close()

	reg := prometheus.NewRegistry()
	require.NoError(t, coordmetrics.Register(reg))
	coordmetrics.Reset()
	step, err := newForcedDecodeStep(t, gateway.New(config.GatewayConfig{Address: server.URL}), "1GiB", "1GiB", map[string]any{
		ParamKVConnector:           kv.NIXL,
		ParamForwardPromptTokenIDs: true,
	})
	require.NoError(t, err)

	recorder := httptest.NewRecorder()
	reqCtx := &pipeline.RequestContext{
		RequestID:    "req-spent-handoff-ids",
		OriginalPath: reqcommon.PathChatCompletions,
		Model:        "llama-3",
		TokenIDs:     []uint32{1, 2, 3},
		KVTransferParams: map[string]any{
			reqcommon.FieldRemoteBlockIDs: []any{1, 2},
			reqcommon.FieldRemoteEngineID: "prefill-pod-a",
		},
		Body: map[string]any{
			"model": "llama-3", "stream": false, "max_tokens": 8,
			"messages": []any{map[string]any{"role": "user", "content": "hi"}},
		},
		ResponseWriter: recorder,
	}

	require.NoError(t, step.(*DecodeStep).Execute(context.Background(), reqCtx))
	require.Len(t, calls, 2, "a forced attempt, then one recompute pass-through")
	require.Equal(t, false, calls[1].stream)
	require.Equal(t, map[string]any{reqcommon.FieldPromptTokenIDs: []any{1.0, 2.0, 3.0}}, calls[1].kvParams,
		"the pass-through keeps only the rendered IDs, not the spent handoff")
	require.InDelta(t, 1.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultFallbackUnreadable), 1e-9)
}

// TestForceStream_SharedStorage_FallbackKeepsKVParams verifies the recompute is
// limited to a one-shot handoff. A kv-shared-storage decode body sets
// do_remote_prefill but names no blocks, since the decode pod re-reads the shared
// store, so the fallback re-sends its kv_transfer_params unchanged and the pod
// still reuses the stored KV.
func TestForceStream_SharedStorage_FallbackKeepsKVParams(t *testing.T) {
	const passthroughReply = `{"request_id":"g","choices":[{"index":0,"token_ids":[1,2,3]}]}`
	var calls []spentHandoffCall
	server := spentHandoffServer(t, "data: not-json\n\n", passthroughReply, &calls)
	defer server.Close()

	reg := prometheus.NewRegistry()
	require.NoError(t, coordmetrics.Register(reg))
	coordmetrics.Reset()
	gwClient := gateway.New(config.GatewayConfig{Address: server.URL})
	step, err := newForcedDecodeStep(t, gwClient, "1GiB", "1GiB", map[string]any{ParamKVConnector: kv.SharedStorage})
	require.NoError(t, err)

	cached := 32
	recorder := httptest.NewRecorder()
	reqCtx := &pipeline.RequestContext{
		RequestID:           "req-shared-storage",
		OriginalPath:        reqcommon.PathVLLMGenerate,
		Model:               "llama-3",
		Stream:              false,
		PrefillCachedTokens: &cached,
		KVTransferParams:    map[string]any{},
		Body: map[string]any{
			"model": "llama-3", "stream": false,
			"token_ids":       []any{1},
			"sampling_params": map[string]any{"max_tokens": 8},
		},
		ResponseWriter: recorder,
	}

	require.NoError(t, step.(*DecodeStep).Execute(context.Background(), reqCtx))
	require.Len(t, calls, 2, "a forced attempt, then one pass-through")
	require.True(t, calls[1].hasKV, "the shared-storage fallback keeps its kv_transfer_params")
	require.Equal(t, calls[0].kvParams, calls[1].kvParams, "the fallback re-sends the same params")
	require.NotNil(t, reqCtx.PrefillCachedTokens, "the prefill cache-hit count still applies")
	require.InDelta(t, 1.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultFallbackUnreadable), 1e-9)
}

// TestForceStream_DeclinedKeepsHandoff covers a NIXL request declined before any
// forced attempt. Nothing used its one-shot handoff, so the pass-through sends it
// intact and the prefill cache-hit count still applies.
func TestForceStream_DeclinedKeepsHandoff(t *testing.T) {
	messages := []any{map[string]any{"role": "user", "content": "hi"}}
	for _, tc := range []struct {
		name   string
		body   map[string]any
		result string
	}{
		{
			name:   "lossy request",
			body:   map[string]any{"model": "llama-3", "stream": false, "max_tokens": 8, "messages": messages, "tools": []any{map[string]any{"type": "function"}}},
			result: coordmetrics.ForceStreamResultFallbackUnsupported,
		},
		{
			name:   "estimate past the cap",
			body:   map[string]any{"model": "llama-3", "stream": false, "max_tokens": 1 << 30, "messages": messages},
			result: coordmetrics.ForceStreamResultFallbackUnbounded,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			const passthroughReply = `{"id":"c","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"ok"}}]}`
			var calls []spentHandoffCall
			server := spentHandoffServer(t, "data: {}\n\n", passthroughReply, &calls)
			defer server.Close()

			reg := prometheus.NewRegistry()
			require.NoError(t, coordmetrics.Register(reg))
			coordmetrics.Reset()
			step, err := newForcedDecodeStep(t, gateway.New(config.GatewayConfig{Address: server.URL}), "1GiB", "1GiB", map[string]any{ParamKVConnector: kv.NIXL})
			require.NoError(t, err)

			prefillCached := 32
			reqCtx := &pipeline.RequestContext{
				RequestID:           "req-declined-handoff",
				OriginalPath:        reqcommon.PathChatCompletions,
				Model:               "llama-3",
				PrefillCachedTokens: &prefillCached,
				KVTransferParams: map[string]any{
					reqcommon.FieldRemoteBlockIDs: []any{1, 2},
					reqcommon.FieldRemoteEngineID: "prefill-pod-a",
				},
				Body:           tc.body,
				ResponseWriter: httptest.NewRecorder(),
			}

			require.NoError(t, step.(*DecodeStep).Execute(context.Background(), reqCtx))
			require.Len(t, calls, 1, "no forced attempt; the pass-through serves the request once")
			require.Equal(t, false, calls[0].stream)
			require.Contains(t, calls[0].kvParams, reqcommon.FieldRemoteBlockIDs, "the unused handoff is sent intact")
			require.NotNil(t, reqCtx.PrefillCachedTokens, "the prefill cache-hit count still applies")
			require.InDelta(t, 1.0, forceStreamCount(t, reg, tc.result), 1e-9)
		})
	}
}

// TestForceStream_LossyFrameSpentHandoff_Recomputes covers the frame-level lossy
// gate on a spent handoff: a plain chat request whose pod streams reasoning by
// default, on a NIXL path whose block handoff the forced attempt already consumed.
// The lossy field is detected mid-stream; the fallback drops the handoff so the
// decode pod recomputes the prompt, and the reply keeps its reasoning.
func TestForceStream_LossyFrameSpentHandoff_Recomputes(t *testing.T) {
	const passthroughReply = `{"id":"c","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"Paris","reasoning":"let me think"}}],"usage":{"prompt_tokens":10,"completion_tokens":2,"total_tokens":12,"prompt_tokens_details":{"cached_tokens":4,"created_cache_tokens":6}}}`
	var calls []spentHandoffCall
	server := spentHandoffServer(t, "data: {\"choices\":[{\"index\":0,\"delta\":{\"reasoning\":\"let me think\"}}]}\n\n", passthroughReply, &calls)
	defer server.Close()

	reg := prometheus.NewRegistry()
	require.NoError(t, coordmetrics.Register(reg))
	coordmetrics.Reset()
	gwClient := gateway.New(config.GatewayConfig{Address: server.URL})
	step, err := newForcedDecodeStep(t, gwClient, "1GiB", "1GiB", map[string]any{ParamKVConnector: kv.NIXL})
	require.NoError(t, err)

	prefillCached := 32
	prefillCreated := 4608
	recorder := httptest.NewRecorder()
	reqCtx := &pipeline.RequestContext{
		RequestID:    "req-lossy-spent",
		OriginalPath: reqcommon.PathChatCompletions,
		Model:        "llama-3",
		Stream:       false,
		// The prefill cache-hit and cache-write counts describe the handoff
		// the recompute drops.
		PrefillCachedTokens:       &prefillCached,
		PrefillCreatedCacheTokens: &prefillCreated,
		KVTransferParams: map[string]any{
			reqcommon.FieldRemoteBlockIDs: []any{1, 2},
			reqcommon.FieldRemoteEngineID: "prefill-pod-a",
		},
		Body: map[string]any{
			"model": "llama-3", "stream": false,
			"messages": []any{map[string]any{"role": "user", "content": "hi"}},
		},
		ResponseWriter: recorder,
	}

	require.NoError(t, step.(*DecodeStep).Execute(context.Background(), reqCtx))
	requireRecomputed(t, calls)
	body, _ := io.ReadAll(recorder.Result().Body)
	require.JSONEq(t, passthroughReply, string(body),
		"the reply keeps the reasoning the fold would drop, and the recompute's own cache counts, not prefill's")
	require.InDelta(t, 1.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultFallbackLossyFrame), 1e-9)
	require.InDelta(t, 0.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultForced), 1e-9)
	require.InDelta(t, 0.0, forceStreamGauge(t, reg), 1e-9, "reservation released after the fallback")
}

// TestForceStream_GenerateKeepsHandoff covers the chunks vLLM 0.32 and later
// stream for /inference/v1/generate: each names the output_mode, and the last one
// of a choice carries its weight_versions. The forced attempt serves the reply,
// since a fallback would run the request again without the spent handoff.
func TestForceStream_GenerateKeepsHandoff(t *testing.T) {
	var calls []spentHandoffCall
	server := spentHandoffServer(t, sse(
		`{"request_id":"g","usage":null,"output_mode":"tokens","choices":[{"index":0,"finish_reason":null,"stop_reason":null,"token_ids":[28715],"routed_experts":null,"sampling_mask":null,"weight_versions":null,"logprobs":null}]}`,
		`{"request_id":"g","usage":null,"output_mode":"tokens","choices":[{"index":0,"finish_reason":"length","stop_reason":null,"token_ids":[314],"routed_experts":null,"sampling_mask":null,"weight_versions":[{"version":"default","start":0,"end":2}],"logprobs":null}]}`,
		`{"request_id":"g","usage":{"prompt_tokens":3,"total_tokens":5,"completion_tokens":2},"output_mode":"tokens","choices":[]}`,
		"[DONE]"), `{}`, &calls)
	defer server.Close()

	reg := prometheus.NewRegistry()
	require.NoError(t, coordmetrics.Register(reg))
	coordmetrics.Reset()
	gwClient := gateway.New(config.GatewayConfig{Address: server.URL})
	step, err := newForcedDecodeStep(t, gwClient, "1GiB", "1GiB", map[string]any{ParamKVConnector: kv.NIXL})
	require.NoError(t, err)

	recorder := httptest.NewRecorder()
	require.NoError(t, step.Execute(t.Context(), &pipeline.RequestContext{
		RequestID:    "req-generate-handoff",
		OriginalPath: reqcommon.PathVLLMGenerate,
		Model:        "m",
		KVTransferParams: map[string]any{
			reqcommon.FieldRemoteBlockIDs: []any{1, 2},
			reqcommon.FieldRemoteEngineID: "prefill-pod-a",
		},
		Body: map[string]any{
			"model": "m", "stream": false,
			"token_ids":       []any{1, 2, 3},
			"output_mode":     "tokens",
			"sampling_params": map[string]any{"max_tokens": 2},
		},
		ResponseWriter: recorder,
	}))

	require.Len(t, calls, 1, "the decode pod runs the request once")
	require.True(t, calls[0].hasKV, "the call that serves the reply carries the handoff")
	require.Equal(t, `{"choices":[{"index":0,"logprobs":null,"token_ids":[28715,314],"finish_reason":"length","stop_reason":null,`+
		`"weight_versions":[{"end":2,"start":0,"version":"default"}]}],"kv_transfer_params":null,"output_mode":"tokens",`+
		`"prompt_logprobs":null,"request_id":"g","usage":{"completion_tokens":2,"prompt_tokens":3,"total_tokens":5}}`, recorder.Body.String())
	require.InDelta(t, 1.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultForced), 1e-9)
}

// TestForceStream_GenerateWeightVersionsFitReservation covers a reply with many
// choices that all run to the token limit and carry weight_versions. The
// per-choice overhead covers the field, so the reply stays within its reservation
// and the forced attempt serves it.
func TestForceStream_GenerateWeightVersionsFitReservation(t *testing.T) {
	const choices = 64
	frames := make([]string, 0, 2*choices+2)
	for i := range choices {
		frames = append(frames,
			fmt.Sprintf(`{"request_id":"g","output_mode":"tokens","choices":[{"index":%d,"token_ids":[1,2]}]}`, i),
			fmt.Sprintf(`{"request_id":"g","output_mode":"tokens","choices":[{"index":%d,"token_ids":[3,4],"finish_reason":"length","weight_versions":[{"version":"default","start":0,"end":4}]}]}`, i))
	}
	frames = append(frames, `{"request_id":"g","output_mode":"tokens","choices":[],"usage":{"prompt_tokens":3,"total_tokens":259,"completion_tokens":256}}`, "[DONE]")
	var calls atomic.Int32
	upstream := deliveryUpstream(t, sse(frames...), `{}`, &calls)
	step, reg := newForceStreamStep(t, upstream.URL, "1GiB")

	recorder := httptest.NewRecorder()
	require.NoError(t, step.Execute(t.Context(), &pipeline.RequestContext{
		RequestID:        "req-generate-choices",
		OriginalPath:     reqcommon.PathVLLMGenerate,
		Model:            "m",
		KVTransferParams: map[string]any{},
		Body: map[string]any{
			"model": "m", "stream": false,
			"token_ids":       []any{1, 2, 3},
			"sampling_params": map[string]any{"max_tokens": 4, "n": choices},
		},
		ResponseWriter: recorder,
	}))

	require.InDelta(t, 1.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultForced), 1e-9)
	require.EqualValues(t, 1, calls.Load(), "the forced attempt serves the reply")
	require.Equal(t, choices, strings.Count(recorder.Body.String(), `"weight_versions":[{"end":4,"start":0,"version":"default"}]`))
}

// TestForceStream_GenerateLongWeightVersionsTripCeiling covers weight_versions
// lists that grew past the per-choice overhead with many weight updates. Every
// chunk is within the frame limit, but together the lists count against the
// reservation, so the reply falls back instead of holding more than it reserved.
func TestForceStream_GenerateLongWeightVersionsTripCeiling(t *testing.T) {
	const choices = 8
	const passthroughReply = `{"request_id":"g","choices":[{"index":0,"token_ids":[1,2]}]}`
	spans := strings.Repeat(`{"version":"default","start":0,"end":1},`, 19) + `{"version":"default","start":1,"end":2}`
	frames := make([]string, 0, choices+1)
	for i := range choices {
		frames = append(frames, fmt.Sprintf(
			`{"request_id":"g","output_mode":"tokens","choices":[{"index":%d,"token_ids":[1,2],"finish_reason":"length","weight_versions":[%s]}]}`, i, spans))
	}
	var calls atomic.Int32
	upstream := deliveryUpstream(t, sse(append(frames, "[DONE]")...), passthroughReply, &calls)
	step, reg := newForceStreamStep(t, upstream.URL, "1GiB")

	recorder := httptest.NewRecorder()
	require.NoError(t, step.Execute(t.Context(), &pipeline.RequestContext{
		RequestID:        "req-generate-spans",
		OriginalPath:     reqcommon.PathVLLMGenerate,
		Model:            "m",
		KVTransferParams: map[string]any{},
		Body: map[string]any{
			"model": "m", "stream": false,
			"token_ids":       []any{1, 2, 3},
			"sampling_params": map[string]any{"max_tokens": 2, "n": choices},
		},
		ResponseWriter: recorder,
	}))

	require.InDelta(t, 1.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultErrorCeiling), 1e-9)
	require.EqualValues(t, 2, calls.Load(), "a forced attempt, then the pass-through")
	require.JSONEq(t, passthroughReply, recorder.Body.String())
}

// TestForceStream_SGLang_SkippedBeforeAttempt covers the kv-sglang connector. An
// SGLang decode server started with --disaggregation-mode=decode has no
// local-prefill path, so a fallback could never recompute the prompt: without a
// bootstrap room it answers 400, and with a room no prefill pairs with it waits.
// Force-streaming is therefore skipped before any attempt, and the single decode
// call goes through the pass-through with its handoff intact.
func TestForceStream_SGLang_SkippedBeforeAttempt(t *testing.T) {
	const passthroughReply = `{"id":"c","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"ok"}}]}`
	var calls []spentHandoffCall
	server := spentHandoffServer(t, "data: {}\n\n", passthroughReply, &calls)
	defer server.Close()

	reg := prometheus.NewRegistry()
	require.NoError(t, coordmetrics.Register(reg))
	coordmetrics.Reset()
	gwClient := gateway.New(config.GatewayConfig{Address: server.URL})
	step, err := newForcedDecodeStep(t, gwClient, "1GiB", "1GiB", map[string]any{ParamKVConnector: kv.SGLang})
	require.NoError(t, err)

	recorder := httptest.NewRecorder()
	reqCtx := &pipeline.RequestContext{
		RequestID:    "req-sglang",
		OriginalPath: reqcommon.PathChatCompletions,
		Model:        "m",
		Stream:       false,
		KVTransferParams: map[string]any{
			reqcommon.FieldBootstrapHost: "10.0.0.5",
			reqcommon.FieldBootstrapPort: 8998,
			reqcommon.FieldBootstrapRoom: int64(12345),
		},
		Body: map[string]any{
			"model": "m", "stream": false, "max_tokens": 16,
			"messages": []any{map[string]any{"role": "user", "content": "hi"}},
		},
		ResponseWriter: recorder,
	}

	require.NoError(t, step.(*DecodeStep).Execute(context.Background(), reqCtx))
	require.Len(t, calls, 1, "one decode call: no forced attempt, so the room is used once")
	require.Equal(t, false, calls[0].stream, "the call is the non-streaming pass-through")
	require.True(t, calls[0].hasKV, "the handoff is sent intact")
	require.EqualValues(t, 12345, calls[0].kvParams.(map[string]any)[reqcommon.FieldBootstrapRoom])
	require.JSONEq(t, passthroughReply, recorder.Body.String())
	require.InDelta(t, 1.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultFallbackUnsupported), 1e-9)
	require.InDelta(t, 0.0, forceStreamGauge(t, reg), 1e-9, "nothing was reserved")
}

// TestForceStream_MessagesThinkingSpentHandoff_PassesThrough covers a Messages
// request that turns thinking on, on a NIXL path carrying a one-shot block
// handoff. Its thinking blocks would make a forced attempt lossy, and the attempt
// would spend the handoff, so the fallback would have to recompute the prompt. The
// request is declined before any forced attempt and served by the pass-through
// with its handoff intact.
func TestForceStream_MessagesThinkingSpentHandoff_PassesThrough(t *testing.T) {
	const passthroughReply = `{"id":"msg_1","type":"message","role":"assistant","content":[{"type":"thinking","thinking":"t"},{"type":"text","text":"hi"}]}`
	var streams []any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		var parsed map[string]any
		_ = json.Unmarshal(raw, &parsed)
		streams = append(streams, parsed["stream"])
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(passthroughReply))
	}))
	defer server.Close()

	reg := prometheus.NewRegistry()
	require.NoError(t, coordmetrics.Register(reg))
	coordmetrics.Reset()
	gwClient := gateway.New(config.GatewayConfig{Address: server.URL})
	step, err := newForcedDecodeStep(t, gwClient, "1GiB", "1GiB", map[string]any{ParamKVConnector: kv.NIXL})
	require.NoError(t, err)

	recorder := httptest.NewRecorder()
	reqCtx := &pipeline.RequestContext{
		RequestID:    "req-thinking-spent",
		OriginalPath: reqcommon.PathMessages,
		Model:        "m",
		Stream:       false,
		KVTransferParams: map[string]any{
			reqcommon.FieldRemoteBlockIDs: []any{1, 2},
			reqcommon.FieldRemoteEngineID: "prefill-pod-a",
		},
		Body: map[string]any{
			"model": "m", "stream": false, "max_tokens": 2048,
			"thinking": json.RawMessage(`{"type":"enabled","budget_tokens":1024}`),
			"messages": []any{map[string]any{"role": "user", "content": "hi"}},
		},
		ResponseWriter: recorder,
	}

	require.NoError(t, step.(*DecodeStep).Execute(context.Background(), reqCtx))
	require.Equal(t, []any{false}, streams, "no forced attempt; the pass-through serves the request once")
	respBody, _ := io.ReadAll(recorder.Result().Body)
	require.JSONEq(t, passthroughReply, string(respBody), "the thinking block reaches the client")
	require.InDelta(t, 1.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultFallbackUnsupported), 1e-9)
	require.InDelta(t, 0.0, forceStreamGauge(t, reg), 1e-9, "nothing was reserved")
}

// TestForceStream_ForwardsPeerTopology covers the peer-topology header on the
// forced decode request. The EPP's topology-affinity filter and scorer read it on
// the decode leg, and the pass-through sets it, so the forced request carries it
// too and both legs are scheduled the same way.
func TestForceStream_ForwardsPeerTopology(t *testing.T) {
	for _, tc := range []struct {
		name     string
		topology string
	}{
		{"set", "zone=a,rack=r1"},
		{"unset", ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var got []string
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				got = r.Header.Values(reqcommon.PeerTopologyHeaderKey)
				w.Header().Set("Content-Type", "text/event-stream")
				w.WriteHeader(http.StatusOK)
				fmt.Fprint(w, "data: {\"id\":\"c\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n")
			}))
			defer server.Close()

			step, reg := newForceStreamStep(t, server.URL, "1GiB")
			reqCtx := &pipeline.RequestContext{
				RequestID:        "req-topology",
				OriginalPath:     reqcommon.PathChatCompletions,
				Model:            "m",
				Stream:           false,
				KVTransferParams: map[string]any{},
				PeerTopology:     tc.topology,
				Body: map[string]any{
					"model": "m", "stream": false, "max_tokens": 16,
					"messages": []any{map[string]any{"role": "user", "content": "hi"}},
				},
				ResponseWriter: httptest.NewRecorder(),
			}

			require.NoError(t, step.Execute(context.Background(), reqCtx))
			require.InDelta(t, 1.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultForced), 1e-9)
			if tc.topology == "" {
				require.Empty(t, got, "no topology header without a prefill topology")
				return
			}
			require.Equal(t, []string{tc.topology}, got, "the forced decode request carries the prefill topology")
		})
	}
}

// TestKVHandoffReplaySafe covers which KV connectors may re-send their decode
// kv_transfer_params on a fallback. kv-shared-storage is replay-safe because its
// decode pod re-reads the shared store, and kv-none names no handoff. Every other
// connector names a one-shot handoff the forced attempt already used, so the
// fallback drops it; a kv-offloading decode pod then recomputes the prompt, as
// vLLM's P2P tier does itself when a fetch fails.
func TestKVHandoffReplaySafe(t *testing.T) {
	for name, want := range map[string]bool{
		kv.SharedStorage: true,
		kv.NIXL:          false,
		kv.SGLang:        false,
		kv.Offloading:    false,
		kv.None:          true,
	} {
		conn, err := kv.Build(name, nil)
		require.NoError(t, err)
		require.Equal(t, want, kvHandoffReplaySafe(conn), name)
	}
}

// TestScanForcedResponse_CRLFFraming verifies the scan handles a CRLF-framed
// stream: ssePayload trims the trailing carriage return, so a \r\n-delimited chat
// stream reassembles the same as an \n-delimited one.
func TestScanForcedResponse_CRLFFraming(t *testing.T) {
	stream := "data: {\"id\":\"c\",\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"hi\"}}]}\r\n\r\n" +
		"data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\r\n\r\n" +
		"data: [DONE]\r\n\r\n"
	r := newSSEReassembler(sseShapeChat, 1)
	require.NoError(t, scanForcedResponse(strings.NewReader(stream), r, forceStreamSizes{ceiling: 1 << 20}, nil, nil))

	choices := decodedReply(t, r)["choices"].([]any)
	require.Len(t, choices, 1)
	msg := choices[0].(map[string]any)["message"].(map[string]any)
	require.Equal(t, "hi", msg["content"], "CRLF framing must reassemble like LF framing")
	require.Equal(t, "stop", choices[0].(map[string]any)["finish_reason"])
}

// TestScanForcedResponse_TerminalMarker checks the buffered path's completeness
// gate: a stream is complete only if it carried the [DONE] marker or a shape
// terminal (a Responses terminal event, or a finish_reason on another shape). A
// clean EOF with neither is a truncation that must fall back, not a 200. The
// Responses case guards the stream that closes on its terminal event with no
// [DONE] line.
func TestScanForcedResponse_TerminalMarker(t *testing.T) {
	tests := []struct {
		name      string
		shape     sseShape
		stream    string
		truncated bool
	}{
		{
			name:   "chat with done",
			shape:  sseShapeChat,
			stream: `data: {"id":"c","choices":[{"index":0,"delta":{"content":"hi"}}]}` + "\n\n" + "data: [DONE]\n\n",
		},
		{
			name:   "chat finish without done",
			shape:  sseShapeChat,
			stream: `data: {"id":"c","choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":"stop"}]}` + "\n\n",
		},
		{
			name:      "chat truncated",
			shape:     sseShapeChat,
			stream:    `data: {"id":"c","choices":[{"index":0,"delta":{"content":"hi"}}]}` + "\n\n",
			truncated: true,
		},
		{
			name:      "empty stream",
			shape:     sseShapeChat,
			stream:    "",
			truncated: true,
		},
		{
			name:   "responses completed without done",
			shape:  sseShapeResponses,
			stream: `data: {"type":"response.output_text.delta","delta":"hi"}` + "\n\n" + `data: {"type":"response.completed","response":{"id":"r","status":"completed"}}` + "\n\n",
		},
		{
			// [DONE] is not enough for Responses: without a terminal event the reply
			// has no status or usage, so it is a truncation and must fall back.
			name:      "responses done without terminal event",
			shape:     sseShapeResponses,
			stream:    `data: {"type":"response.output_text.delta","delta":"hi"}` + "\n\n" + "data: [DONE]\n\n",
			truncated: true,
		},
		{
			name:      "responses truncated",
			shape:     sseShapeResponses,
			stream:    `data: {"type":"response.output_text.delta","delta":"hi"}` + "\n\n",
			truncated: true,
		},
		{
			name:   "messages terminal (message_stop)",
			shape:  sseShapeMessages,
			stream: `data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"hi"}}` + "\n\n" + `data: {"type":"message_stop"}` + "\n\n",
		},
		{
			// A Messages stream cut before message_delta/message_stop has no terminal
			// signal, so it is a truncation and must fall back even with text buffered.
			name:      "messages truncated",
			shape:     sseShapeMessages,
			stream:    `data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"hi"}}` + "\n\n",
			truncated: true,
		},
		{
			// [DONE] is not enough for Messages either: without message_delta/
			// message_stop the reply has no stop_reason or final usage, so a stream
			// that ends on [DONE] alone is still a truncation.
			name:      "messages done without terminal event",
			shape:     sseShapeMessages,
			stream:    `data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"hi"}}` + "\n\n" + "data: [DONE]\n\n",
			truncated: true,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			r := newSSEReassembler(tc.shape, 1)
			err := scanForcedResponse(strings.NewReader(tc.stream), r, forceStreamSizes{ceiling: 1 << 20}, nil, nil)
			if tc.truncated {
				require.ErrorIs(t, err, errForceStreamTruncated)
			} else {
				require.NoError(t, err)
			}
		})
	}
}

// TestScanForcedResponse_TerminalMarker_MultipleChoices checks that with n > 1 a
// finish_reason on one choice does not mark the stream complete: a stream cut
// before every declared choice finished is a truncation.
func TestScanForcedResponse_TerminalMarker_MultipleChoices(t *testing.T) {
	const (
		c0Done = `data: {"id":"c","choices":[{"index":0,"delta":{"content":"a"},"finish_reason":"stop"}]}` + "\n\n"
		c1Part = `data: {"id":"c","choices":[{"index":1,"delta":{"content":"b"}}]}` + "\n\n"
		c1Done = `data: {"id":"c","choices":[{"index":1,"delta":{"content":"b"},"finish_reason":"stop"}]}` + "\n\n"
	)
	tests := []struct {
		name      string
		stream    string
		truncated bool
	}{
		{name: "every choice finished", stream: c0Done + c1Done},
		{name: "done marker", stream: c0Done + c1Part + "data: [DONE]\n\n"},
		{name: "second choice cut mid-stream", stream: c1Part + c0Done, truncated: true},
		{name: "second choice never started", stream: c0Done, truncated: true},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			r := newSSEReassembler(sseShapeChat, 2)
			err := scanForcedResponse(strings.NewReader(tc.stream), r, forceStreamSizes{ceiling: 1 << 20}, nil, nil)
			if tc.truncated {
				require.ErrorIs(t, err, errForceStreamTruncated)
			} else {
				require.NoError(t, err)
			}
		})
	}
}

// TestForceStream_Truncated_BufferedPath_FallsBack covers the buffered path's
// completeness gate end to end: a forced stream cut off (clean EOF) before [DONE]
// and before a finish_reason reassembles into a complete-looking reply, so it
// falls back to the pass-through instead of returning a truncated 200. Generate
// takes the buffered path. The outcome is counted fallback_unreadable.
func TestForceStream_Truncated_BufferedPath_FallsBack(t *testing.T) {
	passthroughReply := `{"request_id":"g","choices":[{"index":0,"token_ids":[1,2,3]}]}`
	var streams []any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		var parsed map[string]any
		_ = json.Unmarshal(raw, &parsed)
		streams = append(streams, parsed["stream"])
		if parsed["stream"] == true {
			w.Header().Set("Content-Type", "text/event-stream")
			w.WriteHeader(http.StatusOK)
			flusher := w.(http.Flusher)
			// One content frame with no finish_reason, then the stream closes with no
			// [DONE] line.
			fmt.Fprint(w, "data: {\"request_id\":\"g\",\"choices\":[{\"index\":0,\"token_ids\":[1]}]}\n\n")
			flusher.Flush()
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(passthroughReply))
	}))
	defer server.Close()

	step, reg := newForceStreamStep(t, server.URL, "1GiB")
	recorder := httptest.NewRecorder()
	reqCtx := &pipeline.RequestContext{
		RequestID:        "req-truncated",
		OriginalPath:     reqcommon.PathVLLMGenerate,
		Model:            "llama-3",
		Stream:           false,
		KVTransferParams: map[string]any{},
		Body: map[string]any{
			"model": "llama-3", "stream": false,
			"token_ids":       []any{1},
			"sampling_params": map[string]any{"max_tokens": 8},
		},
		ResponseWriter: recorder,
	}

	require.NoError(t, step.Execute(context.Background(), reqCtx), "a truncated stream must fall back, not error")
	result := recorder.Result()
	require.Equal(t, http.StatusOK, result.StatusCode, "the client gets the pass-through reply, not a 5xx")
	body, _ := io.ReadAll(result.Body)
	require.JSONEq(t, passthroughReply, string(body))
	require.Equal(t, []any{true, false}, streams, "a forced attempt (stream:true) then a pass-through (stream:false)")
	require.InDelta(t, 1.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultFallbackUnreadable), 1e-9)
	require.InDelta(t, 0.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultForced), 1e-9)
	require.InDelta(t, 0.0, forceStreamGauge(t, reg), 1e-9, "reservation released after the fallback")
}

// TestForceStream_SeveredConnection_BufferedPath_FallsBack covers the read-error
// branch, distinct from a JSON parse error: the forced upstream sends a valid frame
// then severs the connection (a chunked body with no terminating chunk and no
// [DONE]), so the scanner returns a read-upstream error. Nothing reached the
// client, so the request falls back to the pass-through. Counted fallback_unreadable.
func TestForceStream_SeveredConnection_BufferedPath_FallsBack(t *testing.T) {
	passthroughReply := `{"request_id":"g","choices":[{"index":0,"token_ids":[1,2,3]}]}`
	var streams []any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		var parsed map[string]any
		_ = json.Unmarshal(raw, &parsed)
		streams = append(streams, parsed["stream"])
		if parsed["stream"] == true {
			hj, ok := w.(http.Hijacker)
			require.True(t, ok, "the test server must support hijacking")
			conn, buf, err := hj.Hijack()
			require.NoError(t, err)
			defer conn.Close()
			// One complete chunk, then close with no terminating chunk, so the
			// client's chunked read fails mid-stream rather than ending cleanly.
			_, _ = buf.WriteString("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n")
			f := "data: {\"request_id\":\"g\",\"choices\":[{\"index\":0,\"token_ids\":[1]}]}\n\n"
			fmt.Fprintf(buf, "%x\r\n%s\r\n", len(f), f)
			_ = buf.Flush()
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(passthroughReply))
	}))
	defer server.Close()

	step, reg := newForceStreamStep(t, server.URL, "1GiB")
	recorder := httptest.NewRecorder()
	reqCtx := &pipeline.RequestContext{
		RequestID:        "req-severed",
		OriginalPath:     reqcommon.PathVLLMGenerate,
		Model:            "llama-3",
		Stream:           false,
		KVTransferParams: map[string]any{},
		Body: map[string]any{
			"model": "llama-3", "stream": false,
			"token_ids":       []any{1},
			"sampling_params": map[string]any{"max_tokens": 8},
		},
		ResponseWriter: recorder,
	}

	require.NoError(t, step.Execute(context.Background(), reqCtx), "a severed connection must fall back, not error")
	result := recorder.Result()
	require.Equal(t, http.StatusOK, result.StatusCode, "the client gets the pass-through reply, not a 5xx")
	body, _ := io.ReadAll(result.Body)
	require.JSONEq(t, passthroughReply, string(body))
	require.Equal(t, []any{true, false}, streams, "a forced attempt (stream:true) then a pass-through (stream:false)")
	require.InDelta(t, 1.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultFallbackUnreadable), 1e-9)
	require.InDelta(t, 0.0, forceStreamGauge(t, reg), 1e-9, "reservation released after the fallback")
}

// TestForceStream_Responses_OversizedFrame_FallsBack covers the backstop: a
// Responses completed frame whose bytes exceed even the reservation plus the request
// body size. Here the pod emits a 16KB instructions field the request never sent, so
// it is accounted for by neither the reservation (max_output_tokens=16) nor the tiny
// request body. Rather than failing a reply the pod returned intact, the request
// falls back to the pass-through: the client gets 200, counted fallback_oversize.
func TestForceStream_Responses_OversizedFrame_FallsBack(t *testing.T) {
	passthroughReply := `{"id":"resp-1","status":"completed","output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"hi"}]}]}`
	var streams []any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		var parsed map[string]any
		_ = json.Unmarshal(raw, &parsed)
		streams = append(streams, parsed["stream"])
		if parsed["stream"] == true {
			// The completed frame carries a 16KB field the request never sent, so it
			// exceeds the reservation (~2.5KB) plus the tiny request body and trips the
			// scanner's frame cap.
			echo := strings.Repeat("x", 16<<10)
			completed := fmt.Sprintf(`{"type":"response.completed","response":{"id":"resp-1","model":"llama-3","status":"completed","instructions":%q,"output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"hi"}]}]}}`, echo)
			w.Header().Set("Content-Type", "text/event-stream")
			w.WriteHeader(http.StatusOK)
			flusher := w.(http.Flusher)
			for _, f := range []string{
				`{"type":"response.created","response":{"id":"resp-1","model":"llama-3","status":"in_progress"}}`,
				`{"type":"response.output_text.delta","delta":"hi"}`,
				completed,
			} {
				fmt.Fprintf(w, "data: %s\n\n", f)
				flusher.Flush()
			}
			fmt.Fprint(w, "data: [DONE]\n\n")
			flusher.Flush()
			return
		}
		// Fallback pass-through: the pod returns the reply non-streaming.
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(passthroughReply))
	}))
	defer server.Close()

	step, reg := newForceStreamStep(t, server.URL, "1GiB")

	recorder := httptest.NewRecorder()
	reqCtx := &pipeline.RequestContext{
		RequestID:        "req-resp-oversize",
		OriginalPath:     reqcommon.PathResponses,
		Model:            "llama-3",
		Stream:           false,
		KVTransferParams: map[string]any{},
		Body: map[string]any{
			"model":             "llama-3",
			"stream":            false,
			"max_output_tokens": 16,
			"input":             "hi",
		},
		ResponseWriter: recorder,
	}

	require.NoError(t, step.Execute(context.Background(), reqCtx), "an oversized completed frame must fall back, not error")

	result := recorder.Result()
	require.Equal(t, http.StatusOK, result.StatusCode, "the client must get the pod's reply, not a 500")
	body, _ := io.ReadAll(result.Body)
	require.JSONEq(t, passthroughReply, string(body), "the client receives the pass-through reply")

	require.Equal(t, []any{true, false}, streams, "a forced attempt (stream:true) then a pass-through (stream:false)")
	require.InDelta(t, 1.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultFallbackOversize), 1e-9)
	require.InDelta(t, 0.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultForced), 1e-9)
	require.InDelta(t, 0.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultErrorCeiling), 1e-9)
	require.InDelta(t, 0.0, forceStreamGauge(t, reg), 1e-9, "the reservation is released after the fallback")
}

// TestForceStream_Responses_EchoedToolsRelayed covers the oversize-relay: a request
// that declares a large tools menu (far bigger than its max_output_tokens
// reservation) whose completed frame echoes that menu back. The frame fits within
// reservation + request body size, so it is read and relayed verbatim as the reply
// (forced) rather than falling back and regenerating.
func TestForceStream_Responses_EchoedToolsRelayed(t *testing.T) {
	// A ~16KB tools menu the client declares in the request.
	bigTools := strings.Repeat("x", 16<<10)
	var streams []any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		var parsed map[string]any
		_ = json.Unmarshal(raw, &parsed)
		streams = append(streams, parsed["stream"])
		// The completed frame echoes the request's tools back, so it is large even
		// though generation was short. It must be read and relayed, not fall back.
		completed := fmt.Sprintf(`{"type":"response.completed","response":{"id":"resp-1","model":"llama-3","status":"completed","instructions":%q,"output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"hi"}]}]}}`, bigTools)
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		flusher := w.(http.Flusher)
		for _, f := range []string{
			`{"type":"response.created","response":{"id":"resp-1","model":"llama-3","status":"in_progress"}}`,
			`{"type":"response.output_text.delta","delta":"hi"}`,
			completed,
		} {
			fmt.Fprintf(w, "data: %s\n\n", f)
			flusher.Flush()
		}
		fmt.Fprint(w, "data: [DONE]\n\n")
		flusher.Flush()
	}))
	defer server.Close()

	step, reg := newForceStreamStep(t, server.URL, "1GiB")

	recorder := httptest.NewRecorder()
	reqCtx := &pipeline.RequestContext{
		RequestID:        "req-resp-echo",
		OriginalPath:     reqcommon.PathResponses,
		Model:            "llama-3",
		Stream:           false,
		KVTransferParams: map[string]any{},
		Body: map[string]any{
			"model":             "llama-3",
			"stream":            false,
			"max_output_tokens": 16,
			"input":             "hi",
			// The request carries the large tools menu the frame echoes back, so the
			// frame fits within reservation + request body size.
			"instructions": bigTools,
		},
		ResponseWriter: recorder,
	}

	require.NoError(t, step.Execute(context.Background(), reqCtx), "the echoed frame must be relayed, not fall back")
	result := recorder.Result()
	require.Equal(t, http.StatusOK, result.StatusCode)
	require.Equal(t, "application/json", result.Header.Get("Content-Type"))
	require.Equal(t, []any{true}, streams, "only the forced attempt runs; no fallback re-POST")

	var got map[string]any
	body, _ := io.ReadAll(result.Body)
	require.NoError(t, json.Unmarshal(body, &got))
	require.Equal(t, "completed", got["status"], "the pod's completed object is relayed verbatim")
	require.InDelta(t, 1.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultForced), 1e-9)
	require.InDelta(t, 0.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultFallbackOversize), 1e-9)
	require.InDelta(t, 0.0, forceStreamGauge(t, reg), 1e-9, "reservation released after the reply")
}

// TestForceStream_Responses_ReservesRequestEcho covers the Responses terminal
// frame, which echoes the request's tools and instructions back. The reservation
// taken from the shared budget includes the request body size, so the budget and
// its gauge account for the echo the coordinator holds. The per-request cap bounds
// only the generated part, so a request whose echo alone exceeds the cap is still
// force-streamed.
func TestForceStream_Responses_ReservesRequestEcho(t *testing.T) {
	// Larger than the 256KiB per-request cap on its own.
	instructions := strings.Repeat("x", 512<<10)
	var gaugeDuringRequest float64
	var reg *prometheus.Registry
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		gaugeDuringRequest = forceStreamGauge(t, reg)
		completed := fmt.Sprintf(`{"type":"response.completed","response":{"id":"resp-1","model":"m","status":"completed","instructions":%q,"output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"hi"}]}]}}`, instructions)
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		fmt.Fprintf(w, "data: %s\n\n", `{"type":"response.output_text.delta","delta":"hi"}`)
		fmt.Fprintf(w, "data: %s\n\n", completed)
	}))
	defer server.Close()

	reg = prometheus.NewRegistry()
	require.NoError(t, coordmetrics.Register(reg))
	coordmetrics.Reset()
	gwClient := gateway.New(config.GatewayConfig{Address: server.URL})
	step, err := newForcedDecodeStep(t, gwClient, "1GiB", "", map[string]any{})
	require.NoError(t, err)

	recorder := httptest.NewRecorder()
	reqCtx := &pipeline.RequestContext{
		RequestID:        "req-resp-reserve-echo",
		OriginalPath:     reqcommon.PathResponses,
		Model:            "m",
		Stream:           false,
		KVTransferParams: map[string]any{},
		Body: map[string]any{
			"model": "m", "stream": false, "max_output_tokens": 16, "input": "hi",
			"instructions": instructions,
		},
		ResponseWriter: recorder,
	}

	require.NoError(t, step.(*DecodeStep).Execute(context.Background(), reqCtx))
	require.Greater(t, gaugeDuringRequest, float64(len(instructions)),
		"the reservation covers the echoed request, not only the generated text")
	require.InDelta(t, 1.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultForced), 1e-9,
		"an echo larger than the per-request cap is still force-streamed")
	require.InDelta(t, 0.0, forceStreamGauge(t, reg), 1e-9, "the whole reservation is released")
}

// TestForceStream_Responses_EchoBudgetFull_FallsBack verifies a Responses request
// whose echo does not fit the remaining shared budget takes the pass-through
// before any forced attempt, counted fallback_budget.
func TestForceStream_Responses_EchoBudgetFull_FallsBack(t *testing.T) {
	var streams []any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		var parsed map[string]any
		_ = json.Unmarshal(raw, &parsed)
		streams = append(streams, parsed["stream"])
		_, _ = w.Write([]byte(`{"id":"resp-1","status":"completed","output":[]}`))
	}))
	defer server.Close()

	// The budget holds the generated part but not a 64KiB echo.
	step, reg := newForceStreamStep(t, server.URL, "32KiB")
	recorder := httptest.NewRecorder()
	reqCtx := &pipeline.RequestContext{
		RequestID:        "req-resp-echo-full",
		OriginalPath:     reqcommon.PathResponses,
		Model:            "m",
		Stream:           false,
		KVTransferParams: map[string]any{},
		Body: map[string]any{
			"model": "m", "stream": false, "max_output_tokens": 16, "input": "hi",
			"instructions": strings.Repeat("x", 64<<10),
		},
		ResponseWriter: recorder,
	}

	require.NoError(t, step.Execute(context.Background(), reqCtx))
	require.Equal(t, []any{false}, streams, "no forced attempt; the pass-through serves the request once")
	require.InDelta(t, 1.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultFallbackBudget), 1e-9)
	require.InDelta(t, 0.0, forceStreamGauge(t, reg), 1e-9)
}

// TestResponsesEchoBytes verifies only the Responses shape reserves its body
// size; the shapes that reassemble the reply from deltas echo nothing back.
func TestResponsesEchoBytes(t *testing.T) {
	bodyLen := int64(len(`{"model":"m","instructions":"long"}`))
	require.Equal(t, bodyLen, responsesEchoBytes(sseShapeResponses, bodyLen))
	for _, shape := range []sseShape{sseShapeChat, sseShapeText, sseShapeGenerate, sseShapeMessages} {
		require.Zero(t, responsesEchoBytes(shape, bodyLen), "shape %d", shape)
	}
}

// TestForceStreamBudget_TryReserveRejectsNonPositive verifies a zero or negative
// reservation is refused and leaves the live total untouched, so a sum that
// overflowed cannot drive the total negative and let later requests past max.
func TestForceStreamBudget_TryReserveRejectsNonPositive(t *testing.T) {
	b := newForceStreamBudget(1<<30, 256<<10)
	for _, n := range []int64{0, -1, math.MinInt64} {
		require.False(t, b.tryReserve(DecodeStepName, n), "n=%d", n)
		require.Zero(t, b.current.Load(), "n=%d must not change the total", n)
	}
	require.True(t, b.tryReserve(DecodeStepName, 1))
}

// TestForceStream_Responses_EchoOutsidePerRequestCap pins how the two parts of a
// Responses reservation are bounded. The per-request cap applies to the generated
// part only: a declared limit over the cap is still refused (fallback_unbounded),
// however small the body. The echoed body counts only against the shared budget:
// with a per-request cap far below the body size, the request is still forced and
// the reservation covers the body.
func TestForceStream_Responses_EchoOutsidePerRequestCap(t *testing.T) {
	newStep := func(t *testing.T, serverURL string) (*DecodeStep, *prometheus.Registry) {
		t.Helper()
		reg := prometheus.NewRegistry()
		require.NoError(t, coordmetrics.Register(reg))
		coordmetrics.Reset()
		step, err := newForcedDecodeStep(t, gateway.New(config.GatewayConfig{Address: serverURL}), "1GiB", "8KiB", map[string]any{})
		require.NoError(t, err)
		return step.(*DecodeStep), reg
	}

	t.Run("generated over the cap is refused", func(t *testing.T) {
		var streams []any
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			raw, _ := io.ReadAll(r.Body)
			var parsed map[string]any
			_ = json.Unmarshal(raw, &parsed)
			streams = append(streams, parsed["stream"])
			_, _ = w.Write([]byte(`{"id":"resp-1","status":"completed","output":[]}`))
		}))
		defer server.Close()
		step, reg := newStep(t, server.URL)
		reqCtx := &pipeline.RequestContext{
			RequestID: "req-resp-gen-over-cap", OriginalPath: reqcommon.PathResponses, Model: "m",
			KVTransferParams: map[string]any{},
			Body:             map[string]any{"model": "m", "stream": false, "max_output_tokens": 100000, "input": "hi"},
			ResponseWriter:   httptest.NewRecorder(),
		}
		require.NoError(t, step.Execute(context.Background(), reqCtx))
		require.Equal(t, []any{false}, streams)
		require.InDelta(t, 1.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultFallbackUnbounded), 1e-9)
	})

	t.Run("echo over the cap is still forced", func(t *testing.T) {
		instructions := strings.Repeat("x", 64<<10)
		var gaugeDuringRequest float64
		var reg *prometheus.Registry
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			gaugeDuringRequest = forceStreamGauge(t, reg)
			w.Header().Set("Content-Type", "text/event-stream")
			w.WriteHeader(http.StatusOK)
			fmt.Fprintf(w, "data: %s\n\n", fmt.Sprintf(`{"type":"response.completed","response":{"id":"resp-1","status":"completed","instructions":%q,"output":[]}}`, instructions))
		}))
		defer server.Close()
		var step *DecodeStep
		step, reg = newStep(t, server.URL)
		reqCtx := &pipeline.RequestContext{
			RequestID: "req-resp-echo-over-cap", OriginalPath: reqcommon.PathResponses, Model: "m",
			KVTransferParams: map[string]any{},
			Body:             map[string]any{"model": "m", "stream": false, "max_output_tokens": 16, "input": "hi", "instructions": instructions},
			ResponseWriter:   httptest.NewRecorder(),
		}
		require.NoError(t, step.Execute(context.Background(), reqCtx))
		require.InDelta(t, 1.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultForced), 1e-9,
			"a body 8x the per-request cap is still forced")
		require.Greater(t, gaugeDuringRequest, float64(len(instructions)), "the reservation covers the body")
		require.InDelta(t, 0.0, forceStreamGauge(t, reg), 1e-9)
	})
}

// TestForceStream_Responses_TerminalPastEchoAllowance_FallsBack verifies the
// terminal frame is bounded by what was reserved: a frame larger than the
// generated reservation plus the echoed body falls back as fallback_oversize, so
// the frame the coordinator holds can never exceed its reservation.
func TestForceStream_Responses_TerminalPastEchoAllowance_FallsBack(t *testing.T) {
	const passthroughReply = `{"id":"resp-1","status":"completed","output":[]}`
	var streams []any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		var parsed map[string]any
		_ = json.Unmarshal(raw, &parsed)
		streams = append(streams, parsed["stream"])
		if parsed["stream"] != true {
			_, _ = w.Write([]byte(passthroughReply))
			return
		}
		// The pod echoes far more than the request carried.
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		fmt.Fprintf(w, "data: %s\n\n", fmt.Sprintf(`{"type":"response.completed","response":{"id":"resp-1","status":"completed","instructions":%q,"output":[]}}`, strings.Repeat("x", 512<<10)))
	}))
	defer server.Close()

	step, reg := newForceStreamStep(t, server.URL, "1GiB")
	reqCtx := &pipeline.RequestContext{
		RequestID: "req-resp-past-echo", OriginalPath: reqcommon.PathResponses, Model: "m",
		KVTransferParams: map[string]any{},
		Body:             map[string]any{"model": "m", "stream": false, "max_output_tokens": 16, "input": "hi", "instructions": strings.Repeat("x", 4<<10)},
		ResponseWriter:   httptest.NewRecorder(),
	}
	require.NoError(t, step.Execute(context.Background(), reqCtx))
	require.Equal(t, []any{true, false}, streams, "a forced attempt, then the pass-through")
	require.InDelta(t, 1.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultFallbackOversize), 1e-9)
	require.InDelta(t, 0.0, forceStreamGauge(t, reg), 1e-9)
}

// failingWriter is a ResponseWriter whose body writes fail, standing in for a
// client that is gone by the time the forced reply is written.
type failingWriter struct{ header http.Header }

func (f *failingWriter) Header() http.Header       { return f.header }
func (f *failingWriter) WriteHeader(int)           {}
func (f *failingWriter) Write([]byte) (int, error) { return 0, errors.New("write: broken pipe") }

// TestForceStream_FailedClientWriteNotCountedForced verifies a forced reply that
// cannot be written to the client is not counted as forced: the client did not
// receive it.
func TestForceStream_FailedClientWriteNotCountedForced(t *testing.T) {
	frames := []string{
		`{"id":"c","choices":[{"index":0,"delta":{"role":"assistant","content":"hi"}}]}`,
		`{"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}`,
	}
	server := sseServer(t, frames, nil)
	defer server.Close()

	step, reg := newForceStreamStep(t, server.URL, "1GiB")
	reqCtx := &pipeline.RequestContext{
		RequestID:        "req-write-fail",
		OriginalPath:     reqcommon.PathChatCompletions,
		Model:            "llama-3",
		Stream:           false,
		KVTransferParams: map[string]any{},
		Body: map[string]any{
			"model": "llama-3", "stream": false, "max_tokens": 16,
			"messages": []any{map[string]any{"role": "user", "content": "hi"}},
		},
		ResponseWriter: &failingWriter{header: http.Header{}},
	}

	err := step.Execute(context.Background(), reqCtx)
	var written *pipeline.ResponseWrittenError
	require.True(t, errors.As(err, &written), "a reply that could not be written is a failure, got %v", err)
	require.InDelta(t, 0.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultForced), 1e-9,
		"a reply the client did not receive is not counted as forced")
	require.InDelta(t, 0.0, forceStreamGauge(t, reg), 1e-9, "the reservation is released")
}

// TestForceStream_ClientGoneBeforeWriteIsCancellation verifies a forced reply
// whose write fails after the client's request context ended is reported as a
// cancellation, the way the pass-through treats a client that left, and is not
// counted as forced.
func TestForceStream_ClientGoneBeforeWriteIsCancellation(t *testing.T) {
	frames := []string{
		`{"id":"c","choices":[{"index":0,"delta":{"role":"assistant","content":"hi"}}]}`,
		`{"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}`,
	}
	server := sseServer(t, frames, nil)
	defer server.Close()

	step, reg := newForceStreamStep(t, server.URL, "1GiB")
	ctx, cancel := context.WithCancel(context.Background())
	reqCtx := &pipeline.RequestContext{
		RequestID:        "req-client-gone",
		OriginalPath:     reqcommon.PathChatCompletions,
		Model:            "llama-3",
		Stream:           false,
		KVTransferParams: map[string]any{},
		Body: map[string]any{
			"model": "llama-3", "stream": false, "max_tokens": 16,
			"messages": []any{map[string]any{"role": "user", "content": "hi"}},
		},
		// The client leaves while the reply is being written.
		ResponseWriter: &cancelOnWriteWriter{failingWriter: failingWriter{header: http.Header{}}, cancel: cancel},
	}

	err := step.Execute(ctx, reqCtx)
	require.ErrorIs(t, err, context.Canceled, "a client that left is a cancellation, got %v", err)
	require.True(t, pipeline.IsClientCancellation(ctx, err))
	require.InDelta(t, 0.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultForced), 1e-9)
}

// cancelOnWriteWriter cancels the request context when the body is written, then
// fails the write, as a client that disconnects mid-reply does.
type cancelOnWriteWriter struct {
	failingWriter
	cancel context.CancelFunc
}

func (c *cancelOnWriteWriter) Write(b []byte) (int, error) {
	c.cancel()
	return c.failingWriter.Write(b)
}

// TestForceStream_RelaysUpstreamHeaders verifies the forced reply and a forwarded
// upstream error carry the decode response's headers, as the pass-through does.
// Coordinator-internal headers and the stream's own framing and caching headers
// are not copied: they describe the event stream, not the reply that replaces it.
func TestForceStream_RelaysUpstreamHeaders(t *testing.T) {
	newReq := func(w http.ResponseWriter) *pipeline.RequestContext {
		return &pipeline.RequestContext{
			RequestID:        "req-headers",
			OriginalPath:     reqcommon.PathChatCompletions,
			Model:            "llama-3",
			Stream:           false,
			KVTransferParams: map[string]any{},
			Body: map[string]any{
				"model": "llama-3", "stream": false, "max_tokens": 16,
				"messages": []any{map[string]any{"role": "user", "content": "hi"}},
			},
			ResponseWriter: w,
		}
	}

	t.Run("forced reply", func(t *testing.T) {
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			w.Header().Set("X-Session-Token", "dG9rZW4=")
			w.Header().Set(reqcommon.PeerTopologyHeaderKey, "zone=a")
			w.Header().Set("Cache-Control", "no-cache")
			w.Header().Set("Content-Type", "text/event-stream")
			w.WriteHeader(http.StatusOK)
			fmt.Fprint(w, "data: {\"id\":\"c\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n")
		}))
		defer server.Close()
		step, reg := newForceStreamStep(t, server.URL, "1GiB")
		rec := httptest.NewRecorder()
		require.NoError(t, step.Execute(context.Background(), newReq(rec)))
		require.InDelta(t, 1.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultForced), 1e-9)
		require.Equal(t, "dG9rZW4=", rec.Header().Get("X-Session-Token"), "a decode-profile header reaches the client")
		require.Empty(t, rec.Header().Get(reqcommon.PeerTopologyHeaderKey), "a coordinator-internal header is not leaked")
		require.Empty(t, rec.Header().Get("Cache-Control"), "the stream's caching header does not describe the reply")
		require.Equal(t, "application/json", rec.Header().Get("Content-Type"))
	})

	t.Run("forwarded upstream error", func(t *testing.T) {
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			w.Header().Set("Retry-After", "7")
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusTooManyRequests)
			_, _ = w.Write([]byte(`{"error":"slow down"}`))
		}))
		defer server.Close()
		step, _ := newForceStreamStep(t, server.URL, "1GiB")
		rec := httptest.NewRecorder()
		err := step.Execute(context.Background(), newReq(rec))
		var streamed *pipeline.UpstreamStreamedError
		require.True(t, errors.As(err, &streamed))
		require.Equal(t, http.StatusTooManyRequests, rec.Code)
		require.Equal(t, "7", rec.Header().Get("Retry-After"), "the client learns how long to wait")
	})
}

// TestForceStream_ClientCancelMidStreamNotCountedUnreadable verifies a client that
// cancels while the forced stream is being read is not counted fallback_unreadable,
// which reports an unreadable upstream stream; the pod's stream was fine.
func TestForceStream_ClientCancelMidStreamNotCountedUnreadable(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	sent := make(chan struct{})
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		fmt.Fprint(w, "data: {\"id\":\"c\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"}}]}\n\n")
		w.(http.Flusher).Flush()
		close(sent)
		time.Sleep(500 * time.Millisecond)
	}))
	defer server.Close()
	// Cancel once the first frame is out, so the scan is mid-read.
	go func() {
		<-sent
		time.Sleep(50 * time.Millisecond)
		cancel()
	}()

	step, reg := newForceStreamStep(t, server.URL, "1GiB")
	reqCtx := &pipeline.RequestContext{
		RequestID:        "req-cancel-mid",
		OriginalPath:     reqcommon.PathChatCompletions,
		Model:            "llama-3",
		Stream:           false,
		KVTransferParams: map[string]any{},
		Body: map[string]any{
			"model": "llama-3", "stream": false, "max_tokens": 16,
			"messages": []any{map[string]any{"role": "user", "content": "hi"}},
		},
		ResponseWriter: httptest.NewRecorder(),
	}
	err := step.Execute(ctx, reqCtx)
	require.True(t, pipeline.IsClientCancellation(ctx, err), "a client that left is a cancellation, got %v", err)
	require.InDelta(t, 0.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultFallbackUnreadable), 1e-9,
		"the upstream stream was readable; the client left")
	require.InDelta(t, 0.0, forceStreamGauge(t, reg), 1e-9)
}

func TestForceStream_Concurrency(t *testing.T) {
	frames := []string{
		`{"request_id":"c","choices":[{"index":0,"token_ids":[1,2]}],"usage":null}`,
		`{"request_id":"c","choices":[{"index":0,"finish_reason":"length","token_ids":[3]}],"usage":{"total_tokens":3}}`,
	}
	server := sseServer(t, frames, nil)
	defer server.Close()

	// Generate takes the buffered path, where the budget gates each request. One
	// request's reservation is ~2464 bytes (max_tokens=10); a budget of 5000 admits
	// only a couple at a time, so concurrent requests produce a mix of forced and
	// budget-fallback outcomes.
	step, reg := newForceStreamStep(t, server.URL, "5000")

	const n = 50
	var wg sync.WaitGroup
	wg.Add(n)
	for i := 0; i < n; i++ {
		go func() {
			defer wg.Done()
			reqCtx := &pipeline.RequestContext{
				RequestID:        "req-c",
				OriginalPath:     reqcommon.PathVLLMGenerate,
				Model:            "llama-3",
				Stream:           false,
				KVTransferParams: map[string]any{},
				Body: map[string]any{
					"model": "llama-3", "stream": false,
					"token_ids":       []any{1},
					"sampling_params": map[string]any{"max_tokens": 10},
				},
				ResponseWriter: httptest.NewRecorder(),
			}
			require.NoError(t, step.Execute(context.Background(), reqCtx))
		}()
	}
	wg.Wait()

	forced := forceStreamCount(t, reg, coordmetrics.ForceStreamResultForced)
	fallback := forceStreamCount(t, reg, coordmetrics.ForceStreamResultFallbackBudget)
	require.InDelta(t, float64(n), forced+fallback, 1e-9, "every request must be accounted as forced or fallback")
	require.InDelta(t, 0.0, forceStreamGauge(t, reg), 1e-9, "no reservation may leak after all requests complete")
}

// TestForceStream_MidStreamError_ForwardsEnvelope covers an error the pod reports
// after its 200 headers, as an SSE error frame. vLLM's chat, text, and generate
// streams send {"error":{...}} and then [DONE]; its Responses and Messages streams
// send a typed error event and end. The pod's error envelope reaches the client
// with the status the frame names and no fallback re-send, since the pod already
// answered (and a retry would re-send to a pod reporting itself overloaded).
// Counted error_upstream.
func TestForceStream_MidStreamError_ForwardsEnvelope(t *testing.T) {
	tests := []struct {
		name       string
		path       string
		body       map[string]any
		frames     []string
		wantStatus int
		wantBody   string
	}{
		{
			name: "chat error then done",
			path: reqcommon.PathChatCompletions,
			body: map[string]any{"model": "m", "stream": false, "max_tokens": 16, "messages": []any{map[string]any{"role": "user", "content": "hi"}}},
			frames: []string{
				`data: {"id":"c","choices":[{"index":0,"delta":{"role":"assistant","content":"partial"}}]}`,
				`data: {"error":{"message":"Internal server error","type":"InternalServerError","code":500}}`,
				`data: [DONE]`,
			},
			wantStatus: http.StatusInternalServerError,
			wantBody:   `{"error":{"message":"Internal server error","type":"InternalServerError","code":500}}`,
		},
		{
			name: "text error then done",
			path: reqcommon.PathCompletions,
			body: map[string]any{"model": "m", "stream": false, "max_tokens": 16, "prompt": "hi"},
			frames: []string{
				`data: {"id":"c","choices":[{"index":0,"text":"partial"}]}`,
				`data: {"error":{"message":"Service unavailable","type":"ServiceUnavailableError","code":503}}`,
				`data: [DONE]`,
			},
			wantStatus: http.StatusServiceUnavailable,
			wantBody:   `{"error":{"message":"Service unavailable","type":"ServiceUnavailableError","code":503}}`,
		},
		{
			name: "generate error then done",
			path: reqcommon.PathVLLMGenerate,
			body: map[string]any{"model": "m", "stream": false, "token_ids": []any{1}, "sampling_params": map[string]any{"max_tokens": 8}},
			frames: []string{
				`data: {"request_id":"g","choices":[{"index":0,"token_ids":[1]}]}`,
				`data: {"error":{"message":"Internal server error","type":"InternalServerError","code":500}}`,
				`data: [DONE]`,
			},
			wantStatus: http.StatusInternalServerError,
			wantBody:   `{"error":{"message":"Internal server error","type":"InternalServerError","code":500}}`,
		},
		{
			name: "responses error event",
			path: reqcommon.PathResponses,
			body: map[string]any{"model": "m", "stream": false, "max_output_tokens": 16, "input": "hi"},
			frames: []string{
				`data: {"type":"response.output_text.delta","delta":"partial"}`,
				`data: {"type":"error","code":"server_error","message":"boom","param":null}`,
			},
			wantStatus: http.StatusInternalServerError,
			wantBody:   `{"type":"error","code":"server_error","message":"boom","param":null}`,
		},
		{
			name: "messages overloaded error",
			path: reqcommon.PathMessages,
			body: map[string]any{"model": "m", "stream": false, "max_tokens": 16, "messages": []any{map[string]any{"role": "user", "content": "hi"}}},
			frames: []string{
				"event: message_start\n" + `data: {"type":"message_start","message":{"id":"msg_1","role":"assistant"}}`,
				"event: content_block_delta\n" + `data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"partial"}}`,
				"event: error\n" + `data: {"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}`,
			},
			wantStatus: http.StatusServiceUnavailable,
			wantBody:   `{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}`,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var streams []any
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				raw, _ := io.ReadAll(r.Body)
				var parsed map[string]any
				_ = json.Unmarshal(raw, &parsed)
				streams = append(streams, parsed["stream"])
				w.Header().Set("Content-Type", "text/event-stream")
				w.WriteHeader(http.StatusOK)
				for _, f := range tc.frames {
					fmt.Fprintf(w, "%s\n\n", f)
				}
			}))
			defer server.Close()

			step, reg := newForceStreamStep(t, server.URL, "1GiB")
			recorder := httptest.NewRecorder()
			reqCtx := &pipeline.RequestContext{
				RequestID:        "req-midstream-error",
				OriginalPath:     tc.path,
				Model:            "m",
				Stream:           false,
				KVTransferParams: map[string]any{},
				Body:             tc.body,
				ResponseWriter:   recorder,
			}

			err := step.Execute(context.Background(), reqCtx)
			var streamed *pipeline.UpstreamStreamedError
			require.True(t, errors.As(err, &streamed), "a forwarded error must report UpstreamStreamedError, got %v", err)
			require.Equal(t, tc.wantStatus, streamed.StatusCode)

			result := recorder.Result()
			require.Equal(t, tc.wantStatus, result.StatusCode)
			require.Equal(t, "application/json", result.Header.Get("Content-Type"))
			respBody, _ := io.ReadAll(result.Body)
			require.JSONEq(t, tc.wantBody, string(respBody), "the pod's error envelope reaches the client")
			require.Equal(t, []any{true}, streams, "the pod answered; there is no fallback re-send")
			require.InDelta(t, 1.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultErrorUpstream), 1e-9)
			require.InDelta(t, 0.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultForced), 1e-9)
			require.InDelta(t, 0.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultFallbackUnreadable), 1e-9)
			require.InDelta(t, 0.0, forceStreamGauge(t, reg), 1e-9, "reservation released after the error")
		})
	}
}

// TestForceStream_MidStreamErrorSpentHandoff_ForwardsEnvelope covers a mid-stream
// error on a NIXL path whose block handoff the forced attempt already spent. The
// error is forwarded rather than a fallback, so there is no recompute and the
// client gets the pod's error.
func TestForceStream_MidStreamErrorSpentHandoff_ForwardsEnvelope(t *testing.T) {
	const envelope = `{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}`
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		fmt.Fprint(w, "event: error\ndata: "+envelope+"\n\n")
	}))
	defer server.Close()

	reg := prometheus.NewRegistry()
	require.NoError(t, coordmetrics.Register(reg))
	coordmetrics.Reset()
	gwClient := gateway.New(config.GatewayConfig{Address: server.URL})
	step, err := newForcedDecodeStep(t, gwClient, "1GiB", "1GiB", map[string]any{ParamKVConnector: kv.NIXL})
	require.NoError(t, err)

	recorder := httptest.NewRecorder()
	reqCtx := &pipeline.RequestContext{
		RequestID:    "req-midstream-error-spent",
		OriginalPath: reqcommon.PathMessages,
		Model:        "m",
		Stream:       false,
		KVTransferParams: map[string]any{
			reqcommon.FieldRemoteBlockIDs: []any{1, 2},
			reqcommon.FieldRemoteEngineID: "prefill-pod-a",
		},
		Body: map[string]any{
			"model": "m", "stream": false, "max_tokens": 16,
			"messages": []any{map[string]any{"role": "user", "content": "hi"}},
		},
		ResponseWriter: recorder,
	}

	err = step.(*DecodeStep).Execute(context.Background(), reqCtx)
	var streamed *pipeline.UpstreamStreamedError
	require.True(t, errors.As(err, &streamed), "the pod's error is forwarded, got %v", err)
	require.Equal(t, http.StatusServiceUnavailable, recorder.Result().StatusCode)
	respBody, _ := io.ReadAll(recorder.Result().Body)
	require.JSONEq(t, envelope, string(respBody))
	require.InDelta(t, 1.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultErrorUpstream), 1e-9)
}

// TestForceStream_PrefillCacheCounts covers the prefill cache-hit and
// cache-write counts on a forced reply. A decode pod counts the KV blocks
// transferred from prefill as prompt-cache hits and reports no cache writes,
// so the coordinator reports prefill's counts instead, on the forced reply as
// on the pass-through. Each count is written before the reply is encoded, so
// the Content-Length matches the rewritten body.
func TestForceStream_PrefillCacheCounts(t *testing.T) {
	for _, tc := range []struct {
		name       string
		path       string
		body       map[string]any
		frames     []string
		detailsKey string
		createdKey string
		cached     int
		created    int
	}{
		{
			name: "chat",
			path: reqcommon.PathChatCompletions,
			body: map[string]any{
				"model": "m", "stream": false, "max_tokens": 16,
				"messages": []any{map[string]any{"role": "user", "content": "hi"}},
			},
			frames: []string{
				`{"id":"c","model":"m","choices":[{"index":0,"delta":{"role":"assistant","content":"hi"}}]}`,
				`{"id":"c","model":"m","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}`,
				`{"id":"c","model":"m","choices":[],"usage":{"prompt_tokens":100,"completion_tokens":1,"total_tokens":101,"prompt_tokens_details":{"cached_tokens":96,"created_cache_tokens":960}}}`,
			},
			detailsKey: "prompt_tokens_details",
			createdKey: "created_cache_tokens",
			// One digit against the upstream 96 and 960, so a Content-Length
			// computed before the rewrite cannot match the rewritten body by
			// coincidence.
			cached:  7,
			created: 64,
		},
		{
			name: "responses",
			path: reqcommon.PathResponses,
			body: map[string]any{"model": "m", "stream": false, "max_output_tokens": 16, "input": "hi"},
			frames: []string{
				`{"type":"response.output_text.delta","delta":"hi"}`,
				`{"type":"response.completed","response":{"id":"r","object":"response","status":"completed","output":[],"usage":{"input_tokens":100,"output_tokens":1,"total_tokens":101,"input_tokens_details":{"cached_tokens":96,"cache_write_tokens":960}}}}`,
			},
			detailsKey: "input_tokens_details",
			createdKey: "cache_write_tokens",
			cached:     32,
			created:    128,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			server := sseServer(t, tc.frames, nil)
			defer server.Close()

			step, reg := newForceStreamStep(t, server.URL, "1GiB")
			prefillCached, prefillCreated := tc.cached, tc.created
			recorder := httptest.NewRecorder()
			reqCtx := &pipeline.RequestContext{
				RequestID:                 "req-cached",
				OriginalPath:              tc.path,
				Model:                     "m",
				Stream:                    false,
				KVTransferParams:          map[string]any{},
				PrefillCachedTokens:       &prefillCached,
				PrefillCreatedCacheTokens: &prefillCreated,
				Body:                      tc.body,
				ResponseWriter:            recorder,
			}

			require.NoError(t, step.Execute(t.Context(), reqCtx))
			result := recorder.Result()
			respBody, _ := io.ReadAll(result.Body)
			require.Equal(t, strconv.Itoa(len(respBody)), result.Header.Get("Content-Length"))
			var got map[string]any
			require.NoError(t, json.Unmarshal(respBody, &got))
			details := got["usage"].(map[string]any)[tc.detailsKey].(map[string]any)
			require.EqualValues(t, prefillCached, details["cached_tokens"], "the forced reply reports the prefill cache-hit count")
			require.EqualValues(t, prefillCreated, details[tc.createdKey], "the forced reply reports the prefill cache-write count")
			require.InDelta(t, 1.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultForced), 1e-9)
		})
	}
}

// TestForceStream_PromptTokenParity covers the prompt token parity check on a
// forced reply. The check reads the forced reply's usage block, so a decode
// prompt count that differs from the rendered token count is counted the same as
// on the pass-through.
func TestForceStream_PromptTokenParity(t *testing.T) {
	for _, tc := range []struct {
		name      string
		path      string
		body      map[string]any
		frames    []string
		apiType   string
		promptKey string
	}{
		{
			name: "chat",
			path: reqcommon.PathChatCompletions,
			body: map[string]any{
				"model": "m", "stream": false, "max_tokens": 16,
				"messages": []any{map[string]any{"role": "user", "content": "hi"}},
			},
			frames: []string{
				`{"id":"c","model":"m","choices":[{"index":0,"delta":{"role":"assistant","content":"hi"}}]}`,
				`{"id":"c","model":"m","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}`,
				`{"id":"c","model":"m","choices":[],"usage":{"prompt_tokens":5,"completion_tokens":1,"total_tokens":6}}`,
			},
			apiType:   "chat_completions",
			promptKey: "prompt_tokens",
		},
		{
			name: "messages",
			path: reqcommon.PathMessages,
			body: map[string]any{
				"model": "m", "stream": false, "max_tokens": 16,
				"messages": []any{map[string]any{"role": "user", "content": "hi"}},
			},
			frames: []string{
				`{"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","model":"m","usage":{"input_tokens":5,"output_tokens":0}}}`,
				`{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`,
				`{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hi"}}`,
				`{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":1}}`,
				`{"type":"message_stop"}`,
			},
			apiType:   "messages",
			promptKey: "input_tokens",
		},
		{
			name: "responses",
			path: reqcommon.PathResponses,
			body: map[string]any{"model": "m", "stream": false, "max_output_tokens": 16, "input": "hi"},
			frames: []string{
				`{"type":"response.output_text.delta","delta":"hi"}`,
				`{"type":"response.completed","response":{"id":"r","object":"response","status":"completed","output":[],"usage":{"input_tokens":5,"output_tokens":1,"total_tokens":6}}}`,
			},
			apiType:   "responses",
			promptKey: "input_tokens",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			server := sseServer(t, tc.frames, nil)
			defer server.Close()

			step, reg := newForceStreamStep(t, server.URL, "1GiB")
			recorder := httptest.NewRecorder()
			reqCtx := &pipeline.RequestContext{
				RequestID:        "req-forced-parity",
				OriginalPath:     tc.path,
				Model:            "m",
				Stream:           false,
				TokenIDs:         []uint32{1, 2, 3},
				KVTransferParams: map[string]any{},
				Body:             tc.body,
				ResponseWriter:   recorder,
			}

			require.NoError(t, step.Execute(t.Context(), reqCtx))
			require.InDelta(t, 1.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultForced), 1e-9)
			require.InDelta(t, 1.0, counterValue(t, reg, parityMetric, map[string]string{"api_type": tc.apiType}), 1e-9,
				"the forced reply's 5 prompt tokens differ from the 3 rendered")
			var got map[string]any
			respBody, _ := io.ReadAll(recorder.Result().Body)
			require.NoError(t, json.Unmarshal(respBody, &got))
			require.EqualValues(t, 5, got["usage"].(map[string]any)[tc.promptKey], "the check does not change the reply")
		})
	}
}

// sse writes payloads as SSE data lines.
func sse(payloads ...string) string {
	var b strings.Builder
	for _, p := range payloads {
		fmt.Fprintf(&b, "data: %s\n\n", p)
	}
	return b.String()
}

// fillText is one piece of reply content, with characters encoding/json
// escapes. fillFrameCount pieces are more content than the frame an incremental
// reply accumulates before it sends (forceStreamFrameBytes), so the reply
// commits mid-stream.
var fillText = strings.Repeat("ab<c>&", 170)

const fillFrameCount = 17

// fillStream is an SSE stream of head, fillFrameCount copies of fill, then rest.
func fillStream(head []string, fill string, rest ...string) string {
	frames := append([]string(nil), head...)
	for range fillFrameCount {
		frames = append(frames, fill)
	}
	return sse(append(frames, rest...)...)
}

// deliveryUpstream answers a streaming request with stream, written as is, and
// a non-streaming one, the pass-through a fallback sends, with passthrough.
// calls counts the requests it served.
func deliveryUpstream(t *testing.T, stream, passthrough string, calls *atomic.Int32) *httptest.Server {
	t.Helper()
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		raw, _ := io.ReadAll(r.Body)
		var body map[string]any
		_ = json.Unmarshal(raw, &body)
		if body["stream"] != true {
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, passthrough)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		_, _ = io.WriteString(w, stream)
	}))
	t.Cleanup(server.Close)
	return server
}

// newDeliveryStep builds a decode step force-streaming with delivery, and a
// fresh metrics registry.
func newDeliveryStep(t *testing.T, serverURL string, delivery forceStreamDelivery) (*DecodeStep, *prometheus.Registry) {
	t.Helper()
	reg := prometheus.NewRegistry()
	require.NoError(t, coordmetrics.Register(reg))
	coordmetrics.Reset()
	step, err := NewDecodeStep(gateway.New(config.GatewayConfig{Address: serverURL}), map[string]any{})
	require.NoError(t, err)
	require.NoError(t, EnableForceStream([]pipeline.Step{step}, "1GiB", "1GiB", string(delivery)))
	return step.(*DecodeStep), reg
}

var allForceStreamResults = []string{
	coordmetrics.ForceStreamResultForced,
	coordmetrics.ForceStreamResultFallbackBudget,
	coordmetrics.ForceStreamResultFallbackUnbounded,
	coordmetrics.ForceStreamResultFallbackUnsupported,
	coordmetrics.ForceStreamResultFallbackLossyFrame,
	coordmetrics.ForceStreamResultFallbackOversize,
	coordmetrics.ForceStreamResultFallbackUnreadable,
	coordmetrics.ForceStreamResultErrorCeiling,
	coordmetrics.ForceStreamResultErrorUpstream,
	coordmetrics.ForceStreamResultErrorTransport,
	coordmetrics.ForceStreamResultErrorAfterCommit,
}

// deliveryOutcome is what a client and the metrics see of one forced request.
type deliveryOutcome struct {
	err           string
	status        int
	contentLength string
	body          string
	results       map[string]float64
	calls         int32
}

// cloneBody deep-copies a request body built from maps and slices, so each run
// gets a body the step may mutate.
func cloneBody(v any) any {
	switch x := v.(type) {
	case map[string]any:
		out := make(map[string]any, len(x))
		for k, e := range x {
			out[k] = cloneBody(e)
		}
		return out
	case []any:
		out := make([]any, len(x))
		for i, e := range x {
			out[i] = cloneBody(e)
		}
		return out
	default:
		return v
	}
}

// runDelivery serves one forced request through a decode step with delivery; a
// fallback gets deliveryPassthrough.
func runDelivery(t *testing.T, delivery forceStreamDelivery, path string, body map[string]any, stream string) deliveryOutcome {
	t.Helper()
	body = cloneBody(body).(map[string]any)
	var calls atomic.Int32
	server := deliveryUpstream(t, stream, deliveryPassthrough, &calls)
	step, reg := newDeliveryStep(t, server.URL, delivery)
	recorder := httptest.NewRecorder()
	reqCtx := &pipeline.RequestContext{
		RequestID:        "req-delivery",
		OriginalPath:     path,
		Model:            "m",
		Stream:           false,
		KVTransferParams: map[string]any{},
		Body:             body,
		ResponseWriter:   recorder,
	}
	err := step.Execute(t.Context(), reqCtx)

	out := deliveryOutcome{
		err:           fmt.Sprintf("%T", err),
		status:        recorder.Code,
		contentLength: recorder.Header().Get("Content-Length"),
		body:          recorder.Body.String(),
		results:       map[string]float64{},
		calls:         calls.Load(),
	}
	for _, result := range allForceStreamResults {
		if v := forceStreamCount(t, reg, result); v != 0 {
			out.results[result] = v
		}
	}
	return out
}

// The delivery bodies declare no token limit, so an incremental reply reserves
// the frame it accumulates (see frameReservation).
var (
	deliveryChatBody = map[string]any{
		"model": "m", "stream": false,
		"messages": []any{map[string]any{"role": "user", "content": "hi"}},
	}
	deliveryChatN2Body = map[string]any{
		"model": "m", "stream": false, "n": 2,
		"messages": []any{map[string]any{"role": "user", "content": "hi"}},
	}
)

// deliveryPassthrough is the non-streaming reply a fallback receives.
const deliveryPassthrough = `{"id":"p","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"Paris"},"finish_reason":"stop"}]}`

// requireSameOutcome asserts both deliveries recorded result and gave the client
// the same status and bytes after the same upstream calls.
func requireSameOutcome(t *testing.T, result string, buffered, incremental deliveryOutcome) {
	t.Helper()
	require.Equal(t, map[string]float64{result: 1}, buffered.results)
	require.Equal(t, buffered.results, incremental.results, "both deliveries record the same outcome")
	require.Equal(t, buffered.err, incremental.err)
	require.Equal(t, buffered.status, incremental.status)
	require.Equal(t, buffered.body, incremental.body, "both deliveries write the same bytes")
	require.Equal(t, buffered.calls, incremental.calls, "both deliveries make the same upstream calls")
}

// TestParseForceStreamDelivery covers the delivery setting: unset takes
// buffered, both names parse, and any other value fails config load with an
// error naming the setting.
func TestParseForceStreamDelivery(t *testing.T) {
	tests := []struct {
		name    string
		in      string
		want    forceStreamDelivery
		wantErr bool
	}{
		{name: "unset takes buffered", in: "", want: forceStreamDeliveryBuffered},
		{name: "buffered", in: "buffered", want: forceStreamDeliveryBuffered},
		{name: "incremental", in: "incremental", want: forceStreamDeliveryIncremental},
		{name: "unknown value", in: "bogus", wantErr: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := parseForceStreamDelivery(tt.in)
			if tt.wantErr {
				require.Error(t, err)
				require.Contains(t, err.Error(), ParamForceStreamDelivery, "the error names the setting")
				require.Contains(t, err.Error(), tt.in)
				return
			}
			require.NoError(t, err)
			require.Equal(t, tt.want, got)
		})
	}
}

// TestForceStreamDelivery_SameReply runs each upstream stream through both
// deliveries. The reply carries content, so the incremental response commits at
// its first piece: it has no Content-Length, and is otherwise what buffered
// delivery writes.
func TestForceStreamDelivery_SameReply(t *testing.T) {
	const tokenIDs = "1234,1234,1234,1234,1234,1234,1234,1234,1234,1234,1234,1234,1234,1234,1234,1234," +
		"1234,1234,1234,1234,1234,1234,1234,1234,1234,1234,1234,1234,1234,1234,1234,1234," +
		"1234,1234,1234,1234,1234,1234,1234,1234,1234,1234,1234,1234,1234,1234,1234,1234," +
		"1234,1234,1234,1234,1234,1234,1234,1234,1234,1234,1234,1234,1234,1234,1234,1234"
	for _, tc := range []struct {
		name   string
		path   string
		body   map[string]any
		stream string
		// incremental reports whether the shape is delivered incrementally; a
		// reply with several choices is written as buffered delivery writes it.
		incremental bool
	}{
		{
			name:        "chat",
			path:        reqcommon.PathChatCompletions,
			body:        deliveryChatBody,
			incremental: true,
			stream: fillStream(
				[]string{`{"id":"c","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{"role":"assistant","content":""}}]}`},
				fmt.Sprintf(`{"id":"c","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{"content":%q}}]}`, fillText),
				`{"id":"c","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{"content":" <b>world</b>"},"finish_reason":"stop"}]}`,
				`{"id":"c","object":"chat.completion.chunk","created":1,"model":"m","choices":[],"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}}`,
				"[DONE]"),
		},
		{
			// The last fill frame fills the frame of content and takes the held content
			// past the one-frame reservation, but the ceiling is the larger buffered
			// estimate, so both deliveries serve it.
			name:        "frame_fills_past_reservation",
			path:        reqcommon.PathChatCompletions,
			body:        deliveryChatBody,
			incremental: true,
			stream: sse(append(append(append([]string(nil), committingHead...),
				slices.Repeat([]string{fmt.Sprintf(`{"id":"c","model":"m","choices":[{"index":0,"delta":{"content":%q}}]}`, strings.Repeat("x", 1000))}, 16)...),
				fmt.Sprintf(`{"id":"c","model":"m","choices":[{"index":0,"delta":{"content":%q}}]}`, strings.Repeat("y", 2700)),
				`{"id":"c","model":"m","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}`,
				"[DONE]")...),
		},
		{
			name: "chat_multiple_choices",
			path: reqcommon.PathChatCompletions,
			body: deliveryChatN2Body,
			stream: fillStream(
				[]string{`{"id":"c","model":"m","choices":[{"index":0,"delta":{"role":"assistant","content":"A"}},{"index":1,"delta":{"role":"assistant","content":"B"}}]}`},
				fmt.Sprintf(`{"id":"c","model":"m","choices":[{"index":0,"delta":{"content":%q}},{"index":1,"delta":{"content":"b"}}]}`, fillText),
				`{"id":"c","model":"m","choices":[{"index":0,"delta":{"content":"a"},"finish_reason":"stop"}]}`,
				`{"id":"c","model":"m","choices":[{"index":0,"delta":{}}]}`,
				`{"id":"c","model":"m","choices":[{"index":1,"delta":{"content":"b"},"finish_reason":"stop"}]}`,
				"[DONE]"),
		},
		{
			name:        "text",
			path:        reqcommon.PathCompletions,
			incremental: true,
			body:        map[string]any{"model": "m", "stream": false, "prompt": "hi"},
			stream: fillStream(
				[]string{`{"id":"t","object":"text_completion","model":"m","choices":[{"index":0,"text":"He"}]}`},
				fmt.Sprintf(`{"id":"t","object":"text_completion","model":"m","choices":[{"index":0,"text":%q}]}`, fillText),
				`{"id":"t","object":"text_completion","model":"m","choices":[{"index":0,"text":"llo","finish_reason":"length"}]}`,
				"[DONE]"),
		},
		{
			name:        "generate",
			path:        reqcommon.PathVLLMGenerate,
			incremental: true,
			body:        map[string]any{"model": "m", "stream": false, "token_ids": []any{1, 2, 3}},
			stream: fillStream(
				[]string{`{"request_id":"g","choices":[{"index":0,"token_ids":[576,9396]}]}`},
				`{"request_id":"g","choices":[{"index":0,"token_ids":[`+tokenIDs+","+tokenIDs+","+tokenIDs+","+tokenIDs+`]}]}`,
				`{"request_id":"g","choices":[{"index":0,"token_ids":[374],"finish_reason":"length"}]}`,
				"[DONE]"),
		},
		{
			name:        "generate_output_mode",
			path:        reqcommon.PathVLLMGenerate,
			incremental: true,
			body:        map[string]any{"model": "m", "stream": false, "token_ids": []any{1, 2, 3}},
			stream: fillStream(
				[]string{`{"request_id":"g","output_mode":"tokens","choices":[{"index":0,"token_ids":[576,9396]}]}`},
				`{"request_id":"g","output_mode":"tokens","choices":[{"index":0,"token_ids":[`+tokenIDs+","+tokenIDs+","+tokenIDs+","+tokenIDs+`]}]}`,
				`{"request_id":"g","output_mode":"tokens","choices":[{"index":0,"token_ids":[374],"finish_reason":"length","weight_versions":[{"version":"v2","start":0,"end":3}]}]}`,
				"[DONE]"),
		},
		{
			// Less than a frame of content, so only the first piece is sent early.
			name:        "short_reply",
			path:        reqcommon.PathChatCompletions,
			body:        deliveryChatBody,
			incremental: true,
			stream: sse(
				`{"id":"c","model":"m","choices":[{"index":0,"delta":{"role":"assistant","content":"Hello"}}]}`,
				`{"id":"c","model":"m","choices":[{"index":0,"delta":{"content":" world"},"finish_reason":"stop"}]}`,
				"[DONE]"),
		},
		{
			name:        "messages",
			path:        reqcommon.PathMessages,
			incremental: true,
			body:        deliveryChatBody,
			stream: fillStream(
				[]string{
					`{"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","model":"m","usage":{"input_tokens":3,"output_tokens":0}}}`,
					`{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`,
				},
				fmt.Sprintf(`{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":%q}}`, fillText),
				`{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":2}}`,
				`{"type":"message_stop"}`),
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			buffered := runDelivery(t, forceStreamDeliveryBuffered, tc.path, tc.body, tc.stream)
			incremental := runDelivery(t, forceStreamDeliveryIncremental, tc.path, tc.body, tc.stream)

			requireSameOutcome(t, coordmetrics.ForceStreamResultForced, buffered, incremental)
			require.Equal(t, strconv.Itoa(len(buffered.body)), buffered.contentLength)
			if tc.incremental {
				require.Empty(t, incremental.contentLength, "a committed incremental reply carries no Content-Length")
			} else {
				require.Equal(t, buffered.contentLength, incremental.contentLength,
					"a reply the setting does not deliver incrementally is written as buffered delivery writes it")
			}
		})
	}
}

// TestForceStreamDelivery_SameReplyBeforeCommit covers replies that end, or
// fail, before any content folds, so its response never commits: it falls back,
// forwards the error, or writes the buffered reply, the same in every byte as
// buffered delivery, Content-Length included.
func TestForceStreamDelivery_SameReplyBeforeCommit(t *testing.T) {
	for _, tc := range []struct {
		name   string
		path   string
		body   map[string]any
		stream string
		result string
	}{
		{
			name: "responses",
			path: reqcommon.PathResponses,
			body: map[string]any{"model": "m", "stream": false, "max_output_tokens": 16, "input": "hi"},
			stream: sse(
				`{"type":"response.output_text.delta","delta":"Hi"}`,
				`{"type":"response.completed","response":{"id":"r","object":"response","status":"completed","output":[],"usage":{"input_tokens":3,"output_tokens":1}}}`),
			result: coordmetrics.ForceStreamResultForced,
		},
		{
			name: "empty_reply",
			path: reqcommon.PathChatCompletions,
			body: deliveryChatBody,
			stream: sse(
				`{"id":"c","model":"m","choices":[{"index":0,"delta":{"role":"assistant","content":""}}]}`,
				`{"id":"c","model":"m","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}`,
				"[DONE]"),
			result: coordmetrics.ForceStreamResultForced,
		},
		{
			name: "lossy_frame",
			path: reqcommon.PathChatCompletions,
			body: deliveryChatBody,
			stream: sse(
				`{"id":"c","model":"m","choices":[{"index":0,"delta":{"role":"assistant","reasoning":"think"}}]}`,
				`{"id":"c","model":"m","choices":[{"index":0,"delta":{"content":"Paris"},"finish_reason":"stop"}]}`,
				"[DONE]"),
			result: coordmetrics.ForceStreamResultFallbackLossyFrame,
		},
		{
			name: "error_frame",
			path: reqcommon.PathChatCompletions,
			body: deliveryChatBody,
			stream: sse(
				`{"id":"c","model":"m","choices":[{"index":0,"delta":{"role":"assistant","content":""}}]}`,
				`{"error":{"message":"overloaded","type":"server_error","code":503}}`,
				"[DONE]"),
			result: coordmetrics.ForceStreamResultErrorUpstream,
		},
		{
			// Only choice 0 is written as it folds, and it carries no content.
			name: "content_only_in_later_choice",
			path: reqcommon.PathChatCompletions,
			body: deliveryChatN2Body,
			stream: sse(
				`{"id":"c","model":"m","choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":"stop"}]}`,
				`{"id":"c","model":"m","choices":[{"index":1,"delta":{"role":"assistant","content":"B"}}]}`),
			result: coordmetrics.ForceStreamResultFallbackUnreadable,
		},
		{
			name:   "truncated",
			path:   reqcommon.PathChatCompletions,
			body:   deliveryChatBody,
			stream: sse(`{"id":"c","model":"m","choices":[{"index":0,"delta":{"role":"assistant","content":""}}]}`),
			result: coordmetrics.ForceStreamResultFallbackUnreadable,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			buffered := runDelivery(t, forceStreamDeliveryBuffered, tc.path, tc.body, tc.stream)
			incremental := runDelivery(t, forceStreamDeliveryIncremental, tc.path, tc.body, tc.stream)

			requireSameOutcome(t, tc.result, buffered, incremental)
			require.Equal(t, buffered.contentLength, incremental.contentLength)
		})
	}
}

// forcedChatHandler serves a forced non-streaming chat request through step,
// letting a panic reach net/http as the coordinator server does.
func forcedChatHandler(step *DecodeStep) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		_ = step.Execute(r.Context(), &pipeline.RequestContext{
			RequestID:        "req-incremental",
			OriginalPath:     reqcommon.PathChatCompletions,
			Model:            "m",
			Stream:           false,
			KVTransferParams: map[string]any{},
			Body: map[string]any{
				"model": "m", "stream": false,
				"messages": []any{map[string]any{"role": "user", "content": "hi"}},
			},
			ResponseWriter: w,
		})
	}
}

// committingHead and committingFill start a chat reply with more than a frame of
// content, so an incremental reply has committed by the time they end.
var (
	committingHead = []string{`{"id":"c","model":"m","choices":[{"index":0,"delta":{"role":"assistant","content":""}}]}`}
	committingFill = fmt.Sprintf(`{"id":"c","model":"m","choices":[{"index":0,"delta":{"content":%q}}]}`, fillText)
)

// TestForceStreamIncremental_AbortsAfterCommit covers a fault after the reply
// began reaching the client. The 200 is committed, so the request is not
// re-sent; the connection is cut, so the client reads an unexpected EOF rather
// than a reply that ends cleanly without its tail.
func TestForceStreamIncremental_AbortsAfterCommit(t *testing.T) {
	for _, tc := range []struct {
		name   string
		stream string
	}{
		{"error_frame", fillStream(committingHead, committingFill, `{"error":{"message":"engine died","type":"server_error","code":500}}`, "[DONE]")},
		{"lossy_frame", fillStream(committingHead, committingFill, `{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"name":"f"}}]}}]}`, "[DONE]")},
		{"truncated", fillStream(committingHead, committingFill)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var calls atomic.Int32
			upstream := deliveryUpstream(t, tc.stream, "", &calls)
			step, reg := newDeliveryStep(t, upstream.URL, forceStreamDeliveryIncremental)
			coordinator := httptest.NewServer(forcedChatHandler(step))
			t.Cleanup(coordinator.Close)

			resp, err := coordinator.Client().Post(coordinator.URL, "application/json", strings.NewReader("{}"))
			require.NoError(t, err)
			defer resp.Body.Close()
			require.Equal(t, http.StatusOK, resp.StatusCode, "the reply committed with its first piece")
			_, err = io.ReadAll(resp.Body)
			require.ErrorIs(t, err, io.ErrUnexpectedEOF, "the connection is cut")

			require.InDelta(t, 1.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultErrorAfterCommit), 1e-9)
			require.InDelta(t, 0.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultForced), 1e-9)
			require.EqualValues(t, 1, calls.Load(), "a committed reply is not re-sent")
			require.InDelta(t, 0.0, forceStreamGauge(t, reg), 1e-9, "the reservation is released")
		})
	}
}

// TestForceStreamIncremental_RelayedBytesTripCeiling verifies the ceiling
// bounds every content byte the reply relays, not only what it still holds: a
// stream of small frames each well under a frame, whose total passes the
// buffered estimate, trips the ceiling under incremental delivery where a
// held-bytes check alone would relay it without bound.
func TestForceStreamIncremental_RelayedBytesTripCeiling(t *testing.T) {
	// max_tokens 1000 reserves 16*1000 + 256 + 2KiB, about 18KiB; 40 frames of
	// 1000 content bytes are 40KiB, each under a frame.
	frame := fmt.Sprintf(`{"id":"c","model":"m","choices":[{"index":0,"delta":{"content":%q}}]}`, strings.Repeat("x", 1000))
	frames := append(append(append([]string(nil), committingHead...), slices.Repeat([]string{frame}, 40)...),
		`{"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}`, "[DONE]")
	stream := sse(frames...)
	body := map[string]any{
		"model": "m", "stream": false, "max_tokens": 1000,
		"messages": []any{map[string]any{"role": "user", "content": "hi"}},
	}

	// Buffered holds the content, so it trips the ceiling before writing anything
	// and serves the request through the pass-through.
	buffered := runDelivery(t, forceStreamDeliveryBuffered, reqcommon.PathChatCompletions, body, stream)
	require.Equal(t, map[string]float64{coordmetrics.ForceStreamResultErrorCeiling: 1}, buffered.results,
		"buffered delivery trips the held-bytes ceiling")
	require.Equal(t, deliveryPassthrough, buffered.body, "buffered delivery serves the request through the pass-through")

	// Incremental releases what it sends, so the bound must count relayed bytes:
	// it commits on the first frame it sends, then aborts when the relayed total
	// passes the ceiling.
	var calls atomic.Int32
	upstream := deliveryUpstream(t, stream, deliveryPassthrough, &calls)
	step, reg := newDeliveryStep(t, upstream.URL, forceStreamDeliveryIncremental)
	reqCtx := &pipeline.RequestContext{
		RequestID:        "req-relayed-ceiling",
		OriginalPath:     reqcommon.PathChatCompletions,
		Model:            "m",
		Stream:           false,
		KVTransferParams: map[string]any{},
		Body:             map[string]any{"model": "m", "stream": false, "max_tokens": 1000, "messages": []any{map[string]any{"role": "user", "content": "hi"}}},
		ResponseWriter:   httptest.NewRecorder(),
	}
	aborted, _ := executeRecovering(context.Background(), step, reqCtx)
	require.True(t, aborted, "the relayed-bytes ceiling cuts a committed reply that passes it")
	require.InDelta(t, 1.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultErrorAfterCommit), 1e-9,
		"the ceiling past the commit is error_after_commit, not an unbounded relay")
	require.InDelta(t, 0.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultForced), 1e-9)
	require.InDelta(t, 0.0, forceStreamGauge(t, reg), 1e-9, "the reservation is released")
}

// TestForceStreamIncremental_MessagesRelayedBytesTripCeiling is the Messages
// counterpart: its text leaves the reassembler through the Messages drain branch,
// so a stream of small content_delta frames past the buffered estimate must trip
// the relayed-bytes ceiling rather than relay without bound.
func TestForceStreamIncremental_MessagesRelayedBytesTripCeiling(t *testing.T) {
	// max_tokens 1000 reserves about 18KiB; 40 content_delta frames of 1000 bytes
	// are 40KiB, each under a frame.
	delta := fmt.Sprintf(`{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":%q}}`, strings.Repeat("x", 1000))
	frames := append(append([]string{
		`{"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","model":"m","usage":{"input_tokens":3,"output_tokens":0}}}`,
		`{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`,
	}, slices.Repeat([]string{delta}, 40)...),
		`{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":40}}`,
		`{"type":"message_stop"}`)
	stream := sse(frames...)

	var calls atomic.Int32
	upstream := deliveryUpstream(t, stream, deliveryPassthrough, &calls)
	step, reg := newDeliveryStep(t, upstream.URL, forceStreamDeliveryIncremental)
	reqCtx := &pipeline.RequestContext{
		RequestID:        "req-messages-relayed-ceiling",
		OriginalPath:     reqcommon.PathMessages,
		Model:            "m",
		Stream:           false,
		KVTransferParams: map[string]any{},
		Body:             map[string]any{"model": "m", "stream": false, "max_tokens": 1000, "messages": []any{map[string]any{"role": "user", "content": "hi"}}},
		ResponseWriter:   httptest.NewRecorder(),
	}
	aborted, _ := executeRecovering(context.Background(), step, reqCtx)
	require.True(t, aborted, "the relayed-bytes ceiling cuts a committed Messages reply that passes it")
	require.InDelta(t, 1.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultErrorAfterCommit), 1e-9,
		"the ceiling past the commit is error_after_commit")
	require.InDelta(t, 0.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultForced), 1e-9)
	require.InDelta(t, 0.0, forceStreamGauge(t, reg), 1e-9, "the reservation is released")
}

// TestForceStreamIncremental_FailedClientWriteAborts covers a committed reply
// whose write to the client fails: the 200 and the earlier pieces are out, so
// the fault is counted error_after_commit, the connection is cut rather than
// ended cleanly, and the request is not re-sent.
func TestForceStreamIncremental_FailedClientWriteAborts(t *testing.T) {
	stream := fillStream(committingHead, committingFill, `{"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}`, "[DONE]")
	var calls atomic.Int32
	upstream := deliveryUpstream(t, stream, "", &calls)
	step, reg := newDeliveryStep(t, upstream.URL, forceStreamDeliveryIncremental)

	// The writer accepts the committing pieces and fails the one after them.
	w := &failAfterWriter{failingWriter: failingWriter{header: http.Header{}}, accept: 1}
	reqCtx := &pipeline.RequestContext{
		RequestID:        "req-write-abort",
		OriginalPath:     reqcommon.PathChatCompletions,
		Model:            "m",
		Stream:           false,
		KVTransferParams: map[string]any{},
		Body: map[string]any{
			"model": "m", "stream": false,
			"messages": []any{map[string]any{"role": "user", "content": "hi"}},
		},
		ResponseWriter: w,
	}

	aborted, err := executeRecovering(context.Background(), step, reqCtx)
	require.True(t, aborted, "a failed write after the commit aborts the connection, got %v", err)
	require.True(t, w.committed, "the reply had reached the client before the failed write")
	require.InDelta(t, 1.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultErrorAfterCommit), 1e-9,
		"a write failure after the first piece is error_after_commit")
	require.InDelta(t, 0.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultForced), 1e-9)
	require.EqualValues(t, 1, calls.Load(), "a committed reply is not re-sent")
	require.InDelta(t, 0.0, forceStreamGauge(t, reg), 1e-9, "the reservation is released")
}

// TestForceStreamIncremental_ClientGoneAfterCommitIsCancellation covers a
// committed reply whose write fails because the client left mid-reply: it is a
// cancellation, not error_after_commit, the way the pass-through treats a client
// that left.
func TestForceStreamIncremental_ClientGoneAfterCommitIsCancellation(t *testing.T) {
	stream := fillStream(committingHead, committingFill, `{"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}`, "[DONE]")
	var calls atomic.Int32
	upstream := deliveryUpstream(t, stream, "", &calls)
	step, reg := newDeliveryStep(t, upstream.URL, forceStreamDeliveryIncremental)

	ctx, cancel := context.WithCancel(context.Background())
	w := &cancelAfterWriter{failingWriter: failingWriter{header: http.Header{}}, cancel: cancel, accept: 1}
	reqCtx := &pipeline.RequestContext{
		RequestID:        "req-client-gone-committed",
		OriginalPath:     reqcommon.PathChatCompletions,
		Model:            "m",
		Stream:           false,
		KVTransferParams: map[string]any{},
		Body: map[string]any{
			"model": "m", "stream": false,
			"messages": []any{map[string]any{"role": "user", "content": "hi"}},
		},
		ResponseWriter: w,
	}

	aborted, err := executeRecovering(ctx, step, reqCtx)
	require.False(t, aborted, "a client that left is a cancellation, not an abort")
	require.ErrorIs(t, err, context.Canceled, "a client that left mid-reply is a cancellation, got %v", err)
	require.True(t, w.committed, "the reply had reached the client before the client left")
	require.InDelta(t, 0.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultErrorAfterCommit), 1e-9,
		"a client that left is not error_after_commit")
	require.InDelta(t, 0.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultForced), 1e-9)
	require.InDelta(t, 0.0, forceStreamGauge(t, reg), 1e-9, "the reservation is released")
}

// executeRecovering runs step.Execute and reports the error returned and
// whether the call aborted the connection with http.ErrAbortHandler, which the
// coordinator server recovers as the server does for the pass-through.
func executeRecovering(ctx context.Context, step *DecodeStep, reqCtx *pipeline.RequestContext) (aborted bool, err error) {
	defer func() {
		if r := recover(); r != nil {
			if r == http.ErrAbortHandler {
				aborted = true
				return
			}
			panic(r)
		}
	}()
	return false, step.Execute(ctx, reqCtx)
}

// TestForceStreamIncremental_TruncatedWithEndedContextAborts pins the fault
// classification: a fault that is not a read or write failure (here a truncated
// stream) is error_after_commit and aborts even when the context ended, so a
// shutdown or deadline coinciding with the stream cannot end the chunked body
// cleanly without its tail.
func TestForceStreamIncremental_TruncatedWithEndedContextAborts(t *testing.T) {
	// More than a frame of content so the reply commits, then the stream ends
	// with no terminal marker.
	stream := fillStream(committingHead, committingFill)
	var calls atomic.Int32
	upstream := deliveryUpstream(t, stream, "", &calls)
	step, reg := newDeliveryStep(t, upstream.URL, forceStreamDeliveryIncremental)

	ctx, cancel := context.WithCancel(context.Background())
	// The context ends during the reply, but the fault is the truncated stream,
	// not the write.
	w := &cancelOnSuccessfulWriteWriter{failingWriter: failingWriter{header: http.Header{}}, cancel: cancel}
	reqCtx := &pipeline.RequestContext{
		RequestID:        "req-truncated-canceled",
		OriginalPath:     reqcommon.PathChatCompletions,
		Model:            "m",
		Stream:           false,
		KVTransferParams: map[string]any{},
		Body: map[string]any{
			"model": "m", "stream": false,
			"messages": []any{map[string]any{"role": "user", "content": "hi"}},
		},
		ResponseWriter: w,
	}

	aborted, _ := executeRecovering(ctx, step, reqCtx)
	require.True(t, aborted, "a truncated stream past the commit aborts, even with an ended context")
	require.InDelta(t, 1.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultErrorAfterCommit), 1e-9,
		"a non-write fault is error_after_commit, not a client cancellation")
	require.EqualValues(t, 1, calls.Load(), "a committed reply is not re-sent")
	require.InDelta(t, 0.0, forceStreamGauge(t, reg), 1e-9, "the reservation is released")
}

// cancelOnSuccessfulWriteWriter cancels the request context on its first write
// and succeeds, standing in for a shutdown or deadline that ends the context
// while the upstream stream is still being folded.
type cancelOnSuccessfulWriteWriter struct {
	failingWriter
	cancel context.CancelFunc
	once   sync.Once
}

func (w *cancelOnSuccessfulWriteWriter) Write(b []byte) (int, error) {
	w.once.Do(w.cancel)
	return len(b), nil
}

func (w *cancelOnSuccessfulWriteWriter) Flush() {}

// failAfterWriter accepts the first accept body writes, then fails them; with
// accept at 2 the committing pieces reach the client and the next write fails,
// standing in for a client that stopped reading after the reply committed.
type failAfterWriter struct {
	failingWriter
	accept    int
	writes    int
	committed bool
}

func (w *failAfterWriter) Write(b []byte) (int, error) {
	w.writes++
	if w.writes > w.accept {
		return 0, errTestClientWrite
	}
	w.committed = true
	return len(b), nil
}

func (w *failAfterWriter) Flush() {}

// cancelAfterWriter cancels the request context on the write after accept, then
// fails it, standing in for a client that disconnects mid-reply.
type cancelAfterWriter struct {
	failingWriter
	cancel    context.CancelFunc
	accept    int
	writes    int
	committed bool
}

func (w *cancelAfterWriter) Write(b []byte) (int, error) {
	w.writes++
	if w.writes > w.accept {
		w.cancel()
		return 0, errTestClientWrite
	}
	w.committed = true
	return len(b), nil
}

func (w *cancelAfterWriter) Flush() {}

var errTestClientWrite = errors.New("test: client write failed")

// TestForceStreamIncremental_WritesBeforeUpstreamEnds verifies the reply's first
// piece reaches the client once a frame of content has folded, while the
// upstream is still generating, and that the reply carries no Content-Length.
func TestForceStreamIncremental_WritesBeforeUpstreamEnds(t *testing.T) {
	release := make(chan struct{})
	releaseOnce := sync.OnceFunc(func() { close(release) })
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		_, _ = io.WriteString(w, fillStream(committingHead, committingFill))
		w.(http.Flusher).Flush()
		select {
		case <-release:
		case <-r.Context().Done():
			return
		}
		_, _ = io.WriteString(w, sse(`{"id":"c","model":"m","choices":[{"index":0,"delta":{"content":" world"},"finish_reason":"stop"}]}`, "[DONE]"))
	}))
	t.Cleanup(upstream.Close)
	step, reg := newDeliveryStep(t, upstream.URL, forceStreamDeliveryIncremental)
	coordinator := httptest.NewServer(forcedChatHandler(step))
	t.Cleanup(coordinator.Close)
	// Runs first, so the servers' Close does not wait on a held upstream handler.
	t.Cleanup(releaseOnce)

	client := coordinator.Client()
	// Bounds the read below if the first bytes are never flushed.
	client.Timeout = 30 * time.Second
	resp, err := client.Post(coordinator.URL, "application/json", strings.NewReader("{}"))
	require.NoError(t, err)
	defer resp.Body.Close()
	require.EqualValues(t, -1, resp.ContentLength, "an incremental reply carries no Content-Length")

	const head = `{"choices":[{"index":0,"logprobs":null,"message":{"content":"ab\u003cc\u003e\u0026`
	got := make([]byte, len(head))
	_, err = io.ReadFull(resp.Body, got)
	require.NoError(t, err)
	require.Equal(t, head, string(got), "the first piece is written before the upstream finishes")

	releaseOnce()
	rest, err := io.ReadAll(resp.Body)
	require.NoError(t, err)
	var reply struct {
		Choices []struct {
			Message      struct{ Content string } `json:"message"`
			FinishReason string                   `json:"finish_reason"`
		} `json:"choices"`
	}
	require.NoError(t, json.Unmarshal(slices.Concat(got, rest), &reply))
	require.Len(t, reply.Choices, 1)
	require.Equal(t, strings.Repeat(fillText, fillFrameCount)+" world", reply.Choices[0].Message.Content)
	require.Equal(t, "stop", reply.Choices[0].FinishReason)
	require.InDelta(t, 1.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultForced), 1e-9)
}

// TestForceStreamDelivery_Reservation reads the budget a forced request holds
// while the upstream serves it. Buffered delivery reserves the reply estimate.
// Incremental delivery of a single-choice or Messages reply holds one frame at a
// time, so it reserves one frame and the fold state beside it, whatever the
// token limit, and never more than the estimate; with several choices it holds
// the later choices until the stream ends, so it reserves the estimate.
func TestForceStreamDelivery_Reservation(t *testing.T) {
	const frameHold = forceStreamFrameBytes + forceStreamBaseOverheadBytes + forceStreamPerChoiceOverheadBytes
	chat := sse(
		`{"id":"c","model":"m","choices":[{"index":0,"delta":{"role":"assistant","content":"Hello"}}]}`,
		`{"id":"c","model":"m","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}`,
		"[DONE]")
	chatN2 := sse(
		`{"id":"c","model":"m","choices":[{"index":0,"delta":{"role":"assistant","content":"A"}},{"index":1,"delta":{"role":"assistant","content":"B"}}]}`,
		`{"id":"c","model":"m","choices":[{"index":0,"delta":{},"finish_reason":"stop"},{"index":1,"delta":{},"finish_reason":"stop"}]}`,
		"[DONE]")
	messages := sse(
		`{"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","model":"m","usage":{"input_tokens":3,"output_tokens":0}}}`,
		`{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hello"}}`,
		`{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":1}}`,
		`{"type":"message_stop"}`)
	chatBody := func(extra map[string]any) map[string]any {
		body := map[string]any{"model": "m", "stream": false, "messages": []any{map[string]any{"role": "user", "content": "hi"}}}
		for k, v := range extra {
			body[k] = v
		}
		return body
	}
	for _, tc := range []struct {
		name         string
		delivery     forceStreamDelivery
		path         string
		body         map[string]any
		stream       string
		wantReserved int64
		wantResult   string
	}{
		{"buffered_no_token_limit", forceStreamDeliveryBuffered, reqcommon.PathChatCompletions, chatBody(nil), chat,
			defaultForceStreamMaxRequestBytes, coordmetrics.ForceStreamResultForced},
		{"incremental_no_token_limit", forceStreamDeliveryIncremental, reqcommon.PathChatCompletions, chatBody(nil), chat,
			frameHold, coordmetrics.ForceStreamResultForced},
		{"incremental_small_token_limit", forceStreamDeliveryIncremental, reqcommon.PathChatCompletions, chatBody(map[string]any{"max_tokens": 16}), chat,
			16*forceStreamBytesPerToken + forceStreamPerChoiceOverheadBytes + forceStreamBaseOverheadBytes, coordmetrics.ForceStreamResultForced},
		{"buffered_large_token_limit", forceStreamDeliveryBuffered, reqcommon.PathChatCompletions, chatBody(map[string]any{"max_tokens": 100000}), chat,
			0, coordmetrics.ForceStreamResultFallbackUnbounded},
		{"incremental_large_token_limit", forceStreamDeliveryIncremental, reqcommon.PathChatCompletions, chatBody(map[string]any{"max_tokens": 100000}), chat,
			frameHold, coordmetrics.ForceStreamResultForced},
		{"incremental_messages", forceStreamDeliveryIncremental, reqcommon.PathMessages, chatBody(map[string]any{"max_tokens": 100000}), messages,
			frameHold, coordmetrics.ForceStreamResultForced},
		{"incremental_multiple_choices", forceStreamDeliveryIncremental, reqcommon.PathChatCompletions, chatBody(map[string]any{"max_tokens": 16, "n": 2}), chatN2,
			2*(16*forceStreamBytesPerToken+forceStreamPerChoiceOverheadBytes) + forceStreamBaseOverheadBytes, coordmetrics.ForceStreamResultForced},
	} {
		t.Run(tc.name, func(t *testing.T) {
			reg := prometheus.NewRegistry()
			require.NoError(t, coordmetrics.Register(reg))
			coordmetrics.Reset()
			var reserved atomic.Int64
			var seen atomic.Bool
			upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if byStep, err := forceStreamGaugeByStep(reg); err == nil && seen.CompareAndSwap(false, true) {
					reserved.Store(int64(byStep[DecodeStepName]))
				}
				raw, _ := io.ReadAll(r.Body)
				var body map[string]any
				_ = json.Unmarshal(raw, &body)
				if body["stream"] != true {
					w.Header().Set("Content-Type", "application/json")
					_, _ = io.WriteString(w, deliveryPassthrough)
					return
				}
				w.Header().Set("Content-Type", "text/event-stream")
				_, _ = io.WriteString(w, tc.stream)
			}))
			t.Cleanup(upstream.Close)
			step, err := NewDecodeStep(gateway.New(config.GatewayConfig{Address: upstream.URL}), map[string]any{})
			require.NoError(t, err)
			require.NoError(t, EnableForceStream([]pipeline.Step{step}, "1GiB", "", string(tc.delivery)))

			reqCtx := &pipeline.RequestContext{
				RequestID: "req-reservation", OriginalPath: tc.path, Model: "m", Stream: false,
				KVTransferParams: map[string]any{}, Body: tc.body, ResponseWriter: httptest.NewRecorder(),
			}
			require.NoError(t, step.Execute(t.Context(), reqCtx))
			require.Equal(t, tc.wantReserved, reserved.Load(), "bytes reserved while the upstream served the request")
			require.InDelta(t, 1.0, forceStreamCount(t, reg, tc.wantResult), 1e-9)
		})
	}
}

// TestForceStreamIncremental_FramePastCeiling covers a frame past the
// relayed-content ceiling. The scanner's line cap follows the ceiling, not the
// smaller one-frame reservation, so a frame larger than the ceiling trips
// bufio.ErrTooLong: before any content byte it is error_ceiling and falls back.
func TestForceStreamIncremental_FramePastCeiling(t *testing.T) {
	// max_tokens 16 reserves about 2.8KiB, so a 4KiB frame is past the ceiling.
	big := strings.Repeat("x", 4<<10)
	stream := sse(fmt.Sprintf(`{"id":"c","model":"m","choices":[{"index":0,"delta":{"role":"assistant","content":%q}}]}`, big), "[DONE]")
	outcome := runDelivery(t, forceStreamDeliveryIncremental, reqcommon.PathChatCompletions,
		map[string]any{"model": "m", "stream": false, "max_tokens": 16, "messages": []any{map[string]any{"role": "user", "content": "hi"}}}, stream)

	require.Equal(t, map[string]float64{coordmetrics.ForceStreamResultErrorCeiling: 1}, outcome.results)
	require.EqualValues(t, 2, outcome.calls, "the forced attempt, then the pass-through")
	require.Equal(t, deliveryPassthrough, outcome.body)
}

// TestIncrementalReply_FirstContentSendsThenFrames verifies the first content
// piece goes out as soon as it folds, so the client sees the reply start, and
// that later pieces wait until a frame of content has accumulated.
func TestIncrementalReply_FirstContentSendsThenFrames(t *testing.T) {
	recorder := httptest.NewRecorder()
	r := newSSEReassembler(sseShapeChat, 1)
	reply := newIncrementalReply(recorder, http.Header{}, r)
	half := strings.Repeat("x", forceStreamFrameBytes/2)

	r.add(frame(t, fmt.Sprintf(`{"choices":[{"index":0,"delta":{"content":%q}}]}`, "Hi")))
	require.NoError(t, reply.flush())
	require.True(t, reply.committed, "the first content piece is sent at once")
	require.Equal(t, `{"choices":[{"index":0,"logprobs":null,"message":{"content":"Hi`, recorder.Body.String())

	// Less than a frame of further content waits.
	r.add(frame(t, fmt.Sprintf(`{"choices":[{"index":0,"delta":{"content":%q}}]}`, half)))
	require.NoError(t, reply.flush())
	require.Equal(t, `{"choices":[{"index":0,"logprobs":null,"message":{"content":"Hi`, recorder.Body.String(),
		"less than a frame after the first piece waits")

	// A full frame of further content is sent.
	r.add(frame(t, fmt.Sprintf(`{"choices":[{"index":0,"delta":{"content":%q}}]}`, half)))
	require.NoError(t, reply.flush())
	require.Equal(t, `{"choices":[{"index":0,"logprobs":null,"message":{"content":"Hi`+half+half, recorder.Body.String(),
		"a full frame of further content is sent")
}

// TestForceStreamIncremental_CommittedAppliesForcedUsage guards the usage work
// a committed reply does at its end: the parity check reads the block the pod
// reported, then the prefill cache-hit count overwrites the pod's. The stream
// carries more than a frame of content, so the reply is committed when it ends.
func TestForceStreamIncremental_CommittedAppliesForcedUsage(t *testing.T) {
	stream := fillStream(
		[]string{`{"id":"c","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{"role":"assistant","content":""}}]}`},
		fmt.Sprintf(`{"id":"c","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{"content":%q}}]}`, fillText),
		`{"id":"c","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{"content":" end"},"finish_reason":"stop"}]}`,
		`{"id":"c","object":"chat.completion.chunk","created":1,"model":"m","choices":[],"usage":{"prompt_tokens":5,"completion_tokens":2,"total_tokens":7,"prompt_tokens_details":{"cached_tokens":96,"created_cache_tokens":4096}}}`,
		"[DONE]")
	var calls atomic.Int32
	server := deliveryUpstream(t, stream, deliveryPassthrough, &calls)
	defer server.Close()

	step, reg := newDeliveryStep(t, server.URL, forceStreamDeliveryIncremental)
	recorder := httptest.NewRecorder()
	prefillCached, prefillCreated := 7, 12
	reqCtx := &pipeline.RequestContext{
		RequestID:                 "req-committed-usage",
		OriginalPath:              reqcommon.PathChatCompletions,
		Model:                     "m",
		Stream:                    false,
		TokenIDs:                  []uint32{1, 2, 3},
		KVTransferParams:          map[string]any{},
		PrefillCachedTokens:       &prefillCached,
		PrefillCreatedCacheTokens: &prefillCreated,
		Body:                      cloneBody(deliveryChatBody).(map[string]any),
		ResponseWriter:            recorder,
	}
	require.NoError(t, step.Execute(t.Context(), reqCtx))

	require.InDelta(t, 1.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultForced), 1e-9)
	require.Empty(t, recorder.Header().Get("Content-Length"), "a committed incremental reply carries no Content-Length")
	var got map[string]any
	require.NoError(t, json.Unmarshal(recorder.Body.Bytes(), &got))
	usage := got["usage"].(map[string]any)
	details := usage["prompt_tokens_details"].(map[string]any)
	require.EqualValues(t, 7, details["cached_tokens"], "the committed reply carries prefill's cache-hit count, not the pod's 96")
	require.EqualValues(t, 12, details["created_cache_tokens"], "the committed reply carries prefill's cache-write count, not the pod's 4096")
	require.EqualValues(t, 5, usage["prompt_tokens"], "the pod's prompt count stays as the parity check read it")
	require.InDelta(t, 1.0, counterValue(t, reg, parityMetric, map[string]string{"api_type": "chat_completions"}), 1e-9,
		"the parity check read the committed reply's usage block")
}

func TestForceStream_Responses_SegmentedRawInput(t *testing.T) {
	// Exceed forceStreamScanStartBytes (64 KiB) so the fixed SSE scanner buffer
	// sits well below the copy budget for rawInput.
	rawInput := json.RawMessage(fmt.Sprintf("%q", strings.Repeat("f", 256*1024)))
	segmentsReaderType := reflect.TypeOf(reqcommon.NewSegmentsReader(nil))
	ssePayload := "data: {\"type\":\"response.output_text.delta\",\"delta\":\"hi\"}\n\n" +
		"data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp-1\",\"model\":\"m\",\"status\":\"completed\",\"output\":[{\"type\":\"message\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"hi\"}]}]}}\n\n"

	reg := prometheus.NewRegistry()
	require.NoError(t, coordmetrics.Register(reg))
	coordmetrics.Reset()

	capture := true
	var gotBody []byte
	var gotContentLength int64
	var gotBodyType reflect.Type
	var gotHasGetBody bool
	var gaugeDuringRequest float64
	rt := roundTripperFunc(func(r *http.Request) (*http.Response, error) {
		if capture {
			gaugeDuringRequest = forceStreamGauge(t, reg)
			gotBodyType = reflect.TypeOf(r.Body)
			gotContentLength = r.ContentLength
			gotHasGetBody = r.GetBody != nil
			var err error
			gotBody, err = io.ReadAll(r.Body)
			if err != nil {
				return nil, err
			}
		}
		return &http.Response{
			StatusCode: http.StatusOK,
			Header:     http.Header{"Content-Type": []string{"text/event-stream"}},
			Body:       io.NopCloser(strings.NewReader(ssePayload)),
		}, nil
	})
	withStubDefaultTransport(t, rt)

	gwClient := gateway.NewWithTransport(nil, "http://example.invalid")
	rawStep, err := newForcedDecodeStep(t, gwClient, "1GiB", "", map[string]any{})
	require.NoError(t, err)
	step := rawStep.(*DecodeStep)

	baseBody := map[string]any{
		"model":             "m",
		"stream":            false,
		"max_output_tokens": 16,
		"input":             rawInput,
	}
	newReqCtx := func() *pipeline.RequestContext {
		return &pipeline.RequestContext{
			RequestID:        "req-resp-seg",
			OriginalPath:     reqcommon.PathResponses,
			Model:            "m",
			Stream:           false,
			KVTransferParams: map[string]any{},
			Body:             maps.Clone(baseBody),
			ResponseWriter:   httptest.NewRecorder(),
		}
	}

	wantCtx := newReqCtx()
	require.NoError(t, step.prepareDecodeBody(context.Background(), wantCtx))
	wantBytes, err := reqcommon.MarshalRequestBody(forceStreamBody(wantCtx.Body, sseShapeResponses))
	require.NoError(t, err)

	probe := newReqCtx()
	generated, ok := step.budget.estimateReservation(probe)
	require.True(t, ok)

	require.NoError(t, step.Execute(context.Background(), probe))
	require.Equal(t, segmentsReaderType, gotBodyType, "force-stream must install a multi-segment reader for large raw input")
	require.True(t, gotHasGetBody, "force-stream must populate GetBody for retries")
	require.Equal(t, int64(len(wantBytes)), gotContentLength)
	require.Equal(t, wantBytes, gotBody)
	require.InDelta(t, float64(generated+int64(len(wantBytes))), gaugeDuringRequest, 1e-9,
		"reservation must include the full multi-segment body length")
	require.InDelta(t, 1.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultForced), 1e-9)
	require.InDelta(t, 0.0, forceStreamGauge(t, reg), 1e-9, "reservation must be released after completion")

	capture = false
	bytesPerRun := allocedBytesPerRun(func() {
		if runErr := step.Execute(context.Background(), newReqCtx()); runErr != nil {
			t.Fatal(runErr)
		}
	})
	require.Less(t, bytesPerRun, uint64(len(rawInput)/2),
		"force-stream must not copy the 256 KB raw input field")
}

func TestForceStream_EncodeDecodeForwardsECTransferParams(t *testing.T) {
	frames := []string{
		`{"id":"c1","object":"chat.completion.chunk","created":1,"model":"llama-3","choices":[{"index":0,"delta":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}`,
	}
	var captured map[string]any
	server := sseServer(t, frames, &captured)
	defer server.Close()

	reg := prometheus.NewRegistry()
	require.NoError(t, coordmetrics.Register(reg))
	coordmetrics.Reset()

	step, err := newForcedDecodeStep(t, gateway.New(config.GatewayConfig{Address: server.URL}), "1GiB", "1GiB", map[string]any{
		ParamKVConnector: kv.None,
		ParamECConnector: ec.NIXL,
	})
	require.NoError(t, err)

	wantEC := map[string]any{
		"img-hash-1": map[string]any{"peer_host": "10.0.0.1", "peer_port": float64(5501)},
	}
	rec := httptest.NewRecorder()
	reqCtx := &pipeline.RequestContext{
		RequestID:        "req-fs-ed",
		OriginalPath:     reqcommon.PathChatCompletions,
		Model:            "llama-3",
		Stream:           false,
		ECTransferParams: []map[string]any{wantEC},
		Body: map[string]any{
			"model":      "llama-3",
			"stream":     false,
			"max_tokens": 8,
			"messages":   []any{map[string]any{"role": "user", "content": "describe"}},
		},
		ResponseWriter: rec,
	}

	require.NoError(t, step.(*DecodeStep).Execute(t.Context(), reqCtx))
	require.NotNil(t, captured)
	require.Equal(t, true, captured[reqcommon.FieldStream])
	require.Equal(t, wantEC, captured[reqcommon.FieldECTransferParams])
	require.Equal(t, http.StatusOK, rec.Code)
	require.Contains(t, rec.Body.String(), `"content":"ok"`)
}
