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

package engine

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"runtime"
	"strconv"
	"sync"
	"testing"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	reqdataprodprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/approximateprefix"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/inflightload"
	mmproducer "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/multimodal"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/tokenizer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/forwardtokens"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/anthropic"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/openai"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/requestheader/outlenbucket"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/screener/disaggregatedsetrollout"
	rendezvousfilter "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/rendezvous"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol/parsing"
)

type stubNamedPlugin struct {
	typedName fwkplugin.TypedName
}

func (p stubNamedPlugin) TypedName() fwkplugin.TypedName { return p.typedName }

type stubTokenizerPlugin struct {
	typedName fwkplugin.TypedName
	backend   string
}

func (p stubTokenizerPlugin) TypedName() fwkplugin.TypedName { return p.typedName }
func (p stubTokenizerPlugin) Backend() string                { return p.backend }

type customEnvelopeTestParser struct {
	*openai.OpenAIParser
}

func (p customEnvelopeTestParser) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "custom-parser", Name: "custom"}
}

type capturingDirector struct {
	noopDirector
	mu       sync.Mutex
	pod      *fwkdl.EndpointMetadata
	target   string
	captured *fwkrequest.InferenceRequestBody
	plugins  []fwkplugin.Plugin
}

func (d *capturingDirector) Plugins() []fwkplugin.Plugin { return d.plugins }

func (d *capturingDirector) HandleRequest(_ context.Context, reqCtx *requestcontrol.RequestContext, body *fwkrequest.InferenceRequestBody) (*requestcontrol.RequestContext, error) {
	d.mu.Lock()
	d.captured = body
	d.mu.Unlock()
	reqCtx.IncomingModelName = body.Model
	reqCtx.TargetModelName = body.Model
	reqCtx.TargetPod = d.pod
	reqCtx.TargetEndpoint = d.target
	reqCtx.SchedulingRequest = &fwksched.InferenceRequest{
		RequestID:   reqCtx.Request.ID,
		TargetModel: body.Model,
		Headers:     reqCtx.Request.Headers,
		Body:        body,
	}
	return reqCtx, nil
}

func newEnvelopeTestRegistry(parsers ...fwkrh.Parser) *parsing.ParserRegistry {
	return parsing.NewParserRegistry(parsers, logr.Discard())
}

func openEnvelopeTestSession(t *testing.T, eng *Engine, path string, trusted bool, extraHeaders map[string]string) *Session {
	t.Helper()
	headers := map[string]string{
		":method":      http.MethodPost,
		":path":        path,
		"content-type": "application/json",
		"x-request-id": "req-1",
	}
	for k, v := range extraHeaders {
		headers[k] = v
	}
	sess := eng.NewSession(t.Context())
	action, err := sess.OnRequestHeaders(t.Context(), RequestHeadersInput{
		Method:        http.MethodPost,
		Path:          path,
		Headers:       headers,
		HasBody:       true,
		TrustedCaller: trusted,
	})
	require.NoError(t, err)
	require.True(t, action.NeedBody)
	return sess
}

func TestOnRequestBody_EnvelopeFastPath_64MiBZeroCopy(t *testing.T) {
	// Not parallel so runtime.ReadMemStats TotalAlloc measures only this test.
	const payloadSize = 64 << 20
	prefix := []byte(`{"model":"llama-3-8b","stream":true,"max_completion_tokens":128,"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,`)
	suffix := []byte(`"}}]}]}`)
	raw := make([]byte, 0, len(prefix)+payloadSize+len(suffix))
	raw = append(raw, prefix...)
	raw = append(raw, bytes.Repeat([]byte("A"), payloadSize)...)
	raw = append(raw, suffix...)

	reg := newEnvelopeTestRegistry(openai.NewOpenAIParser())
	pod := &fwkdl.EndpointMetadata{Address: "10.0.0.9", Port: "8000"}
	dir := &capturingDirector{pod: pod, target: "10.0.0.9:8000"}
	eng := NewWithDependencies(Dependencies{Director: dir, ParserRegistry: reg})

	// Warmup and functional check (untrusted caller, exercising OnRequestBody fast path).
	sess := openEnvelopeTestSession(t, eng, "/v1/chat/completions", false, nil)
	dec, err := sess.OnRequestBody(t.Context(), raw, nil)
	require.NoError(t, err)
	sess.Close(t.Context())

	require.Nil(t, dec.MutatedBody)
	assert.Equal(t, strconv.Itoa(len(raw)), dec.HeaderMutations.Set["Content-Length"])
	require.NotNil(t, dir.captured)
	assert.Nil(t, dir.captured.ChatCompletions, "envelope fast path must skip typed ChatCompletions struct decode")
	assert.True(t, sameSlice(raw, dir.captured.RawBody), "RawBody must alias inbound wire bytes")
	assert.Equal(t, "llama-3-8b", dir.captured.Model)
	assert.True(t, dir.captured.Stream)
	require.NotNil(t, dir.captured.MaxOutputTokens)
	assert.Equal(t, int64(128), *dir.captured.MaxOutputTokens)

	payloadMap, ok := dir.captured.Payload.(fwkrequest.PayloadMap)
	require.True(t, ok)
	msgsRaw, ok := payloadMap["messages"].(json.RawMessage)
	require.True(t, ok)
	assert.Greater(t, len(msgsRaw), payloadSize)

	// Measure heap allocations for a single 64 MiB Session.OnRequestBody call.
	sess2 := openEnvelopeTestSession(t, eng, "/v1/chat/completions", false, nil)
	defer sess2.Close(t.Context())
	runtime.GC()
	var before, after runtime.MemStats
	runtime.ReadMemStats(&before)
	dec2, err := sess2.OnRequestBody(t.Context(), raw, nil)
	runtime.ReadMemStats(&after)
	require.NoError(t, err)
	require.Nil(t, dec2.MutatedBody)

	allocBytes := after.TotalAlloc - before.TotalAlloc
	assert.Less(t, allocBytes, uint64(1<<20), "64 MiB envelope fast path allocated %d bytes (expected << 1 MiB)", allocBytes)
}

func TestOnRequestBody_EnvelopeFastPath_SanitizationStripAndReject(t *testing.T) {
	t.Parallel()

	reg := newEnvelopeTestRegistry(openai.NewOpenAIParser(), anthropic.NewAnthropicParser())

	endpoints := []struct {
		name      string
		path      string
		body      string
		keepField string
	}{
		{
			name:      "chat_completions",
			path:      "/v1/chat/completions",
			body:      `{"model":"llama-3-8b","messages":[{"role":"user","content":"hello"}],"kv_transfer_params":{"do_remote_prefill":true},"prompt_token_ids":[1,2,3]}`,
			keepField: "messages",
		},
		{
			name:      "completions_string",
			path:      "/v1/completions",
			body:      `{"model":"llama-3-8b","prompt":"hello world","kv_transfer_params":{"do_remote_prefill":true},"prompt_token_ids":[1,2,3]}`,
			keepField: "prompt",
		},
		{
			name:      "responses",
			path:      "/v1/responses",
			body:      `{"model":"llama-3-8b","input":"hello","kv_transfer_params":{"do_remote_prefill":true},"prompt_token_ids":[1,2,3]}`,
			keepField: "input",
		},
		{
			name:      "anthropic_messages",
			path:      "/v1/messages",
			body:      `{"model":"claude","messages":[{"role":"user","content":"hello"}],"kv_transfer_params":{"do_remote_prefill":true},"prompt_token_ids":[1,2,3]}`,
			keepField: "messages",
		},
	}

	callers := []struct {
		name         string
		trusted      bool
		extraHeaders map[string]string
	}{
		{name: "untrusted", trusted: false},
		{
			name:         "trusted_passthrough_unsanitized",
			trusted:      true,
			extraHeaders: map[string]string{reqcommon.UnsanitizedBodyHeaderKey: "true"},
		},
	}

	for _, ep := range endpoints {
		for _, caller := range callers {
			t.Run("strip_"+ep.name+"_"+caller.name, func(t *testing.T) {
				t.Parallel()
				dir := newTrustedCallerTestDirector(t, reqcommon.BodyFieldsSanitizationPolicyStrip, nil)
				eng := NewWithDependencies(Dependencies{Director: dir, ParserRegistry: reg})
				sess := openEnvelopeTestSession(t, eng, ep.path, caller.trusted, caller.extraHeaders)
				defer sess.Close(t.Context())

				dec, err := sess.OnRequestBody(t.Context(), []byte(ep.body), nil)
				require.NoError(t, err)
				require.NotNil(t, dec.MutatedBody, "stripping kv_transfer_params must produce MutatedBody")
				assert.Equal(t, strconv.Itoa(len(dec.MutatedBody)), dec.HeaderMutations.Set["Content-Length"])

				var wire map[string]any
				require.NoError(t, json.Unmarshal(dec.MutatedBody, &wire))
				assert.NotContains(t, wire, reqcommon.FieldKVTransferParams)
				assert.NotContains(t, wire, reqcommon.FieldPromptTokenIDs)
				assert.Contains(t, wire, ep.keepField)
			})

			t.Run("reject_"+ep.name+"_"+caller.name, func(t *testing.T) {
				t.Parallel()
				dir := newTrustedCallerTestDirector(t, reqcommon.BodyFieldsSanitizationPolicyReject, nil)
				eng := NewWithDependencies(Dependencies{Director: dir, ParserRegistry: reg})
				sess := openEnvelopeTestSession(t, eng, ep.path, caller.trusted, caller.extraHeaders)
				defer sess.Close(t.Context())

				_, err := sess.OnRequestBody(t.Context(), []byte(ep.body), nil)
				require.Error(t, err)
				var commonErr errcommon.Error
				require.ErrorAs(t, err, &commonErr)
				assert.Equal(t, errcommon.BadRequest, commonErr.Code)
			})
		}
	}
}

func TestOnRequestBody_EnvelopeFastPath_InvalidBodiesFallbackParity(t *testing.T) {
	t.Parallel()

	openAIParser := openai.NewOpenAIParser()
	anthropicParser := anthropic.NewAnthropicParser()
	reg := newEnvelopeTestRegistry(openAIParser, anthropicParser)
	pod := &fwkdl.EndpointMetadata{Address: "10.0.0.11", Port: "8000"}

	cases := []struct {
		name   string
		path   string
		parser fwkrh.Parser
		body   string
	}{
		{
			name:   "chat_malformed_json",
			path:   "/v1/chat/completions",
			parser: openAIParser,
			body:   `{"model":"m","messages":[{`,
		},
		{
			name:   "chat_empty_messages",
			path:   "/v1/chat/completions",
			parser: openAIParser,
			body:   `{"model":"m","messages":[]}`,
		},
		{
			name:   "chat_missing_messages",
			path:   "/v1/chat/completions",
			parser: openAIParser,
			body:   `{"model":"m"}`,
		},
		{
			name:   "chat_non_object_message_element",
			path:   "/v1/chat/completions",
			parser: openAIParser,
			body:   `{"model":"m","messages":["not-an-object"]}`,
		},
		{
			name:   "chat_second_message_non_object",
			path:   "/v1/chat/completions",
			parser: openAIParser,
			body:   `{"model":"m","messages":[{"role":"user","content":"hi"},42]}`,
		},
		{
			name:   "chat_invalid_tools_type",
			path:   "/v1/chat/completions",
			parser: openAIParser,
			body:   `{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":"bad"}`,
		},
		{
			name:   "chat_invalid_stream_type",
			path:   "/v1/chat/completions",
			parser: openAIParser,
			body:   `{"model":"m","messages":[{"role":"user","content":"hi"}],"stream":"yes"}`,
		},
		{
			name:   "completions_empty_prompt",
			path:   "/v1/completions",
			parser: openAIParser,
			body:   `{"model":"m","prompt":""}`,
		},
		{
			name:   "completions_case_variant_prompt_only",
			path:   "/v1/completions",
			parser: openAIParser,
			body:   `{"model":"m","Prompt":"hello"}`,
		},
		{
			name:   "responses_missing_input",
			path:   "/v1/responses",
			parser: openAIParser,
			body:   `{"model":"m"}`,
		},
		{
			name:   "messages_empty_messages",
			path:   "/v1/messages",
			parser: anthropicParser,
			body:   `{"model":"claude","messages":[]}`,
		},
		{
			name:   "messages_non_object_element",
			path:   "/v1/messages",
			parser: anthropicParser,
			body:   `{"model":"claude","messages":["bad"]}`,
		},
		{
			name:   "messages_invalid_system",
			path:   "/v1/messages",
			parser: anthropicParser,
			body:   `{"model":"claude","system":123,"messages":[{"role":"user","content":"hi"}]}`,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			headers := map[string]string{
				":method":      http.MethodPost,
				":path":        tc.path,
				"content-type": "application/json",
			}
			_, directErr := tc.parser.ParseRequest(t.Context(), []byte(tc.body), headers)
			require.Error(t, directErr)

			dir := &capturingDirector{pod: pod, target: "10.0.0.11:8000"}
			eng := NewWithDependencies(Dependencies{Director: dir, ParserRegistry: reg})
			sess := openEnvelopeTestSession(t, eng, tc.path, false, nil)
			defer sess.Close(t.Context())

			_, sessErr := sess.OnRequestBody(t.Context(), []byte(tc.body), nil)
			require.Error(t, sessErr)
			var commonErr errcommon.Error
			require.ErrorAs(t, sessErr, &commonErr)
			assert.Equal(t, errcommon.BadRequest, commonErr.Code)
			assert.Equal(t, directErr.Error(), commonErr.Msg)
		})
	}
}

func TestOnRequestBody_EnvelopeFastPath_PluginAndTelemetryFallback(t *testing.T) {
	t.Parallel()

	reg := newEnvelopeTestRegistry(openai.NewOpenAIParser())
	pod := &fwkdl.EndpointMetadata{Address: "10.0.0.12", Port: "8000"}
	raw := []byte(`{"model":"llama-3-8b","stream":true,"messages":[{"role":"user","content":"hi"}]}`)

	t.Run("default_uses_envelope_fast_path", func(t *testing.T) {
		t.Parallel()
		dir := &capturingDirector{pod: pod, target: "10.0.0.12:8000"}
		eng := NewWithDependencies(Dependencies{Director: dir, ParserRegistry: reg})
		sess := openEnvelopeTestSession(t, eng, "/v1/chat/completions", false, nil)
		defer sess.Close(t.Context())

		_, err := sess.OnRequestBody(t.Context(), raw, nil)
		require.NoError(t, err)
		require.NotNil(t, dir.captured)
		assert.Nil(t, dir.captured.ChatCompletions)
	})

	t.Run("tool_calling_telemetry_falls_back_to_parser", func(t *testing.T) {
		t.Parallel()
		dir := &capturingDirector{pod: pod, target: "10.0.0.12:8000"}
		eng := NewWithDependencies(Dependencies{
			Config:         Config{EnableToolCallingTelemetry: true},
			Director:       dir,
			ParserRegistry: reg,
		})
		sess := openEnvelopeTestSession(t, eng, "/v1/chat/completions", false, nil)
		defer sess.Close(t.Context())

		_, err := sess.OnRequestBody(t.Context(), raw, nil)
		require.NoError(t, err)
		require.NotNil(t, dir.captured)
		assert.NotNil(t, dir.captured.ChatCompletions)
	})

	for _, pluginType := range []string{
		outlenbucket.PluginType,
		forwardtokens.PluginType,
		mmproducer.ProducerType,
		reqdataprodprefix.ApproxPrefixCachePluginType,
		reqdataprodprefix.MultiClusterPluginType,
		rendezvousfilter.MultiClusterFilterType,
		disaggregatedsetrollout.PluginType,
	} {
		t.Run("struct_reading_plugin_"+pluginType+"_falls_back_to_parser", func(t *testing.T) {
			t.Parallel()
			dir := &capturingDirector{pod: pod, target: "10.0.0.12:8000"}
			eng := NewWithDependencies(Dependencies{
				Director:       dir,
				ParserRegistry: reg,
				PluginHandle: stubHandlePlugins{plugins: map[string]fwkplugin.Plugin{
					pluginType: stubNamedPlugin{typedName: fwkplugin.TypedName{Type: pluginType, Name: pluginType}},
				}},
			})
			sess := openEnvelopeTestSession(t, eng, "/v1/chat/completions", false, nil)
			defer sess.Close(t.Context())

			_, err := sess.OnRequestBody(t.Context(), raw, nil)
			require.NoError(t, err)
			require.NotNil(t, dir.captured)
			assert.NotNil(t, dir.captured.ChatCompletions)
		})
	}

	t.Run("non_vllm_token_producer_falls_back_to_parser", func(t *testing.T) {
		t.Parallel()
		dir := &capturingDirector{pod: pod, target: "10.0.0.12:8000"}
		eng := NewWithDependencies(Dependencies{
			Director:       dir,
			ParserRegistry: reg,
			PluginHandle: stubHandlePlugins{plugins: map[string]fwkplugin.Plugin{
				tokenizer.PluginType: stubTokenizerPlugin{
					typedName: fwkplugin.TypedName{Type: tokenizer.PluginType, Name: tokenizer.PluginType},
					backend:   tokenizer.BackendEstimate,
				},
			}},
		})
		sess := openEnvelopeTestSession(t, eng, "/v1/chat/completions", false, nil)
		defer sess.Close(t.Context())

		_, err := sess.OnRequestBody(t.Context(), raw, nil)
		require.NoError(t, err)
		require.NotNil(t, dir.captured)
		assert.NotNil(t, dir.captured.ChatCompletions)
	})

	t.Run("vllm_token_producer_requires_pretokenized_context", func(t *testing.T) {
		t.Parallel()
		dir := &capturingDirector{pod: pod, target: "10.0.0.12:8000"}
		eng := NewWithDependencies(Dependencies{
			Director:       dir,
			ParserRegistry: reg,
			PluginHandle: stubHandlePlugins{plugins: map[string]fwkplugin.Plugin{
				tokenizer.PluginType: stubTokenizerPlugin{
					typedName: fwkplugin.TypedName{Type: tokenizer.PluginType, Name: tokenizer.PluginType},
					backend:   tokenizer.BackendVLLM,
				},
			}},
		})

		sessNoCtx := openEnvelopeTestSession(t, eng, "/v1/chat/completions", false, nil)
		_, err := sessNoCtx.OnRequestBody(t.Context(), raw, nil)
		sessNoCtx.Close(t.Context())
		require.NoError(t, err)
		require.NotNil(t, dir.captured)
		assert.NotNil(t, dir.captured.ChatCompletions)

		ctxWithTokens := reqcommon.WithPreTokenizedPrompt(t.Context(), &reqcommon.PromptTokens{TokenIDs: []uint32{1, 2, 3}})
		sessWithCtx := openEnvelopeTestSession(t, eng, "/v1/chat/completions", false, nil)
		_, err = sessWithCtx.OnRequestBody(ctxWithTokens, raw, nil)
		sessWithCtx.Close(t.Context())
		require.NoError(t, err)
		require.NotNil(t, dir.captured)
		assert.Nil(t, dir.captured.ChatCompletions)
	})

	t.Run("inflight_load_falls_back_when_chat_has_modalities", func(t *testing.T) {
		t.Parallel()
		dir := &capturingDirector{
			pod:    pod,
			target: "10.0.0.12:8000",
			plugins: []fwkplugin.Plugin{
				stubNamedPlugin{typedName: fwkplugin.TypedName{Type: inflightload.InFlightLoadProducerType, Name: "inflight"}},
			},
		}
		eng := NewWithDependencies(Dependencies{Director: dir, ParserRegistry: reg})

		sessPlain := openEnvelopeTestSession(t, eng, "/v1/chat/completions", false, nil)
		_, err := sessPlain.OnRequestBody(t.Context(), raw, nil)
		sessPlain.Close(t.Context())
		require.NoError(t, err)
		assert.Nil(t, dir.captured.ChatCompletions)

		rawWithModalities := []byte(`{"model":"llama-3-8b","modalities":["text","audio"],"messages":[{"role":"user","content":"hi"}]}`)
		sessMod := openEnvelopeTestSession(t, eng, "/v1/chat/completions", false, nil)
		_, err = sessMod.OnRequestBody(t.Context(), rawWithModalities, nil)
		sessMod.Close(t.Context())
		require.NoError(t, err)
		assert.NotNil(t, dir.captured.ChatCompletions)
	})

	t.Run("custom_parser_falls_back_to_parser", func(t *testing.T) {
		t.Parallel()
		customReg := newEnvelopeTestRegistry(customEnvelopeTestParser{OpenAIParser: openai.NewOpenAIParser()})
		dir := &capturingDirector{pod: pod, target: "10.0.0.12:8000"}
		eng := NewWithDependencies(Dependencies{Director: dir, ParserRegistry: customReg})
		sess := openEnvelopeTestSession(t, eng, "/v1/chat/completions", false, nil)
		defer sess.Close(t.Context())

		_, err := sess.OnRequestBody(t.Context(), raw, nil)
		require.NoError(t, err)
		require.NotNil(t, dir.captured)
		assert.NotNil(t, dir.captured.ChatCompletions)
	})
}
