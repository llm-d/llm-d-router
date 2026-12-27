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

package requestcontrol

import (
	"context"
	"encoding/json"
	"errors"
	"net/url"
	"strconv"
	"strings"
	"testing"
	"time"

	"cloud.google.com/go/aiplatform/apiv1beta1/aiplatformpb"
	"github.com/google/go-cmp/cmp"
	promtestutil "github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/require"
	"google.golang.org/genproto/googleapis/api/httpbody"
	"google.golang.org/protobuf/proto"
	"google.golang.org/protobuf/testing/protocmp"
	"google.golang.org/protobuf/types/known/structpb"
	"k8s.io/apimachinery/pkg/types"
	"sigs.k8s.io/controller-runtime/pkg/log"
	ctrlmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	sglangapiv1 "github.com/llm-d/llm-d-router/pkg/common/grpc/sglang/gen/apiv1"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/gen/vllmpb"
	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/anthropic"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/openai"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/sglanggrpc"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/sglanghttp"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/vertexai"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/vllmhttp"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/vllminference"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

const (
	eppBodyFieldsSanitizedMetric       = "llm_d_epp_body_fields_sanitized_total"
	eppTrustedCallerAuthFailuresMetric = "llm_d_epp_trusted_caller_auth_failures_total"
)

func requireTrustedCallerAuthFailureMetric(t *testing.T, wantReason string) {
	t.Helper()
	requireTrustedCallerAuthFailureMetricForCheck(t, metrics.TrustedCallerAuthCheckBodyFields, wantReason)
}

func requireTrustedCallerAuthFailureMetricForCheck(t *testing.T, wantCheck, wantReason string) {
	t.Helper()
	requireTrustedCallerAuthFailureMetricCount(t, wantCheck, wantReason, 1)
}

func requireTrustedCallerAuthFailureMetricCount(t *testing.T, wantCheck, wantReason string, wantCount int) {
	t.Helper()
	if wantReason == "" {
		require.NoError(t, promtestutil.GatherAndCompare(ctrlmetrics.Registry, strings.NewReader(""), eppTrustedCallerAuthFailuresMetric))
		return
	}
	want := `
# HELP llm_d_epp_trusted_caller_auth_failures_total [ALPHA] Total number of trusted caller authentication checks (body fields or routing headers) that failed, by check and reason.
# TYPE llm_d_epp_trusted_caller_auth_failures_total counter
llm_d_epp_trusted_caller_auth_failures_total{check="` + wantCheck + `",reason="` + wantReason + `"} ` + strconv.Itoa(wantCount) + `
`
	require.NoError(t, promtestutil.GatherAndCompare(ctrlmetrics.Registry, strings.NewReader(want), eppTrustedCallerAuthFailuresMetric))
}

type sanitizeInspectProducer struct {
	called   bool
	seenKeys map[string]bool
}

func (p *sanitizeInspectProducer) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "test-sanitize-inspect", Name: "inspect"}
}

func (p *sanitizeInspectProducer) Produces() map[fwkplugin.DataKey]any { return nil }
func (p *sanitizeInspectProducer) Consumes() fwkplugin.DataDependencies {
	return fwkplugin.DataDependencies{}
}

func (p *sanitizeInspectProducer) Produce(_ context.Context, req *fwksched.InferenceRequest, _ []fwksched.Endpoint) error {
	p.called = true
	p.seenKeys = make(map[string]bool)
	if m, ok := req.Body.Payload.(fwkrequest.PayloadMap); ok {
		for k := range m {
			p.seenKeys[k] = true
		}
	}
	return nil
}

func newSanitizeScheduleResult() *fwksched.SchedulingResult {
	endpoint := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{
		Address: "192.168.1.100",
		Port:    "8000",
		ID:      types.NamespacedName{Name: "pod1", Namespace: "default"},
	}, nil, fwkdl.NewAttributes())
	return &fwksched.SchedulingResult{
		PrimaryProfileName: "default",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"default": {TargetEndpoints: []fwksched.Endpoint{endpoint}},
		},
	}
}

func TestDirector_SanitizesExternalTextRoutes(t *testing.T) {
	metrics.Register()

	cases := []struct {
		name      string
		path      string
		wantRoute string
		parser    fwkrh.Parser
		baseField string
	}{
		{
			name:      "chat completions",
			path:      reqcommon.PathChatCompletions,
			wantRoute: reqcommon.APITypeChatCompletions.String(),
			parser:    openai.NewOpenAIParser(),
			baseField: `"messages":[{"role":"user","content":"hi"}]`,
		},
		{
			name:      "string completions",
			path:      reqcommon.PathCompletions,
			wantRoute: reqcommon.APITypeCompletions.String(),
			parser:    openai.NewOpenAIParser(),
			baseField: `"prompt":"hello"`,
		},
		{
			name:      "string-array completions",
			path:      reqcommon.PathCompletions,
			wantRoute: reqcommon.APITypeCompletions.String(),
			parser:    openai.NewOpenAIParser(),
			baseField: `"prompt":["hello","world"]`,
		},
		{
			name:      "messages",
			path:      reqcommon.PathMessages,
			wantRoute: reqcommon.APITypeMessages.String(),
			parser:    anthropic.NewAnthropicParser(),
			baseField: `"max_tokens":16,"messages":[{"role":"user","content":"hi"}]`,
		},
		{
			name:      "responses",
			path:      reqcommon.PathResponses,
			wantRoute: reqcommon.APITypeResponses.String(),
			parser:    openai.NewOpenAIParser(),
			baseField: `"input":"hi"`,
		},
	}

	for _, tc := range cases {
		raw := []byte(`{"model":"llama-3-8b",` + tc.baseField +
			`,"prompt_token_ids":[1,2,3]` +
			`,"prompt_render_fingerprint":"fp-1"` +
			`,"render_fingerprint":"fp-2"` +
			`,"kv_transfer_params":{"prompt_token_ids":[4,5],"do_remote_prefill":true}` +
			`,"ec_transfer_params":{"image":[]}` +
			`,"input_ids":[6,7]` +
			`,"bootstrap_host":"10.0.0.66","bootstrap_port":8998,"bootstrap_room":7` +
			`,"routed_dp_rank":9,"data_parallel_rank":9,"disagg_prefill_dp_rank":3}`)

		t.Run(tc.name+"/default strips before producers and preserves PreRequest KV injection", func(t *testing.T) {
			metrics.Reset()
			producer := &sanitizeInspectProducer{}
			kvInjector := &mockPreRequestPlugin{
				name: "kv-injector",
				modifyFn: func(r *fwksched.InferenceRequest) {
					r.Body.MutatePayloadMap(func(m fwkrequest.PayloadMap) {
						m[reqcommon.FieldKVTransferParams] = map[string]any{"remote_kv_source": "10.0.0.1:8000"}
					})
				},
			}
			datalayer.RegisterScopeSpecs([]fwkplugin.Plugin{producer, kvInjector})

			dir, ctx := newSinglePodDirector(t, newSanitizeScheduleResult())
			dir.requestControlPlugins = *NewConfig().
				WithAdmissionPlugins(newMockAdmissionPlugin("admit", nil)).
				WithDataProducerPlugins(producer).
				WithPreRequestPlugins(kvInjector)

			headers := map[string]string{":path": tc.path}
			parsed, err := tc.parser.ParseRequest(ctx, raw, headers)
			require.NoError(t, err)
			reqCtx := &RequestContext{
				Request: &Request{ID: "req-1", Headers: headers, RawBody: raw},
				Parser:  tc.parser,
			}

			_, err = dir.HandleRequest(ctx, reqCtx, parsed.Body)
			require.NoError(t, err)
			require.True(t, producer.called, "producer must run on stripped request")
			for _, field := range reqcommon.ExternalTextRouteSanitizedFields {
				require.False(t, producer.seenKeys[field], "producer must not observe client field %s", field)
			}

			var out map[string]any
			require.NoError(t, json.Unmarshal(reqCtx.Request.RawBody, &out))
			for _, field := range []string{
				reqcommon.FieldPromptTokenIDs,
				reqcommon.FieldPromptRenderFingerprint,
				reqcommon.FieldRenderFingerprint,
				reqcommon.FieldECTransferParams,
				reqcommon.FieldInputIDs,
				reqcommon.FieldBootstrapHost,
				reqcommon.FieldBootstrapPort,
				reqcommon.FieldBootstrapRoom,
				reqcommon.FieldRoutedDPRank,
				reqcommon.FieldDataParallelRank,
				reqcommon.FieldDisaggPrefillDPRank,
			} {
				require.NotContains(t, out, field, "repackaged body must omit client field %s", field)
			}
			require.Equal(t, map[string]any{"remote_kv_source": "10.0.0.1:8000"}, out[reqcommon.FieldKVTransferParams],
				"PreRequest plugin KV transfer metadata must survive client stripping")

			wantMetric := `
# HELP llm_d_epp_body_fields_sanitized_total [ALPHA] Total number of external text-route requests where client-supplied prompt token, fingerprint, KV transfer, or EC transfer fields were stripped or rejected.
# TYPE llm_d_epp_body_fields_sanitized_total counter
llm_d_epp_body_fields_sanitized_total{action="stripped",component="epp",route="` + tc.wantRoute + `"} 1
`
			require.NoError(t, promtestutil.GatherAndCompare(ctrlmetrics.Registry, strings.NewReader(wantMetric), eppBodyFieldsSanitizedMetric))
		})

		t.Run(tc.name+"/reject policy returns 400 before producers", func(t *testing.T) {
			metrics.Reset()
			producer := &sanitizeInspectProducer{}
			datalayer.RegisterScopeSpecs([]fwkplugin.Plugin{producer})

			dir, ctx := newSinglePodDirector(t, newSanitizeScheduleResult())
			dir.requestControlPlugins = *NewConfig().
				WithAdmissionPlugins(newMockAdmissionPlugin("admit", nil)).
				WithDataProducerPlugins(producer).
				WithBodyFieldsSanitizationPolicy(reqcommon.BodyFieldsSanitizationPolicyReject)

			headers := map[string]string{":path": tc.path}
			parsed, err := tc.parser.ParseRequest(ctx, raw, headers)
			require.NoError(t, err)
			reqCtx := &RequestContext{
				Request: &Request{ID: "req-2", Headers: headers, RawBody: raw},
				Parser:  tc.parser,
			}

			_, err = dir.HandleRequest(ctx, reqCtx, parsed.Body)
			var reqErr errcommon.Error
			require.ErrorAs(t, err, &reqErr)
			require.Equal(t, errcommon.BadRequest, reqErr.Code)
			require.False(t, producer.called, "rejected request must not reach data producers")

			wantMetric := `
# HELP llm_d_epp_body_fields_sanitized_total [ALPHA] Total number of external text-route requests where client-supplied prompt token, fingerprint, KV transfer, or EC transfer fields were stripped or rejected.
# TYPE llm_d_epp_body_fields_sanitized_total counter
llm_d_epp_body_fields_sanitized_total{action="rejected",component="epp",route="` + tc.wantRoute + `"} 1
`
			require.NoError(t, promtestutil.GatherAndCompare(ctrlmetrics.Registry, strings.NewReader(wantMetric), eppBodyFieldsSanitizedMetric))
		})

		t.Run(tc.name+"/trustCaller policy preserves fields for internal callers", func(t *testing.T) {
			metrics.Reset()
			producer := &sanitizeInspectProducer{}
			datalayer.RegisterScopeSpecs([]fwkplugin.Plugin{producer})

			dir, ctx := newSinglePodDirector(t, newSanitizeScheduleResult())
			dir.requestControlPlugins = *NewConfig().
				WithAdmissionPlugins(newMockAdmissionPlugin("admit", nil)).
				WithDataProducerPlugins(producer).
				WithBodyFieldsSanitizationPolicy(reqcommon.BodyFieldsSanitizationPolicyTrustCaller)

			headers := map[string]string{":path": tc.path}
			parsed, err := tc.parser.ParseRequest(ctx, raw, headers)
			require.NoError(t, err)
			reqCtx := &RequestContext{
				Request: &Request{ID: "req-3", Headers: headers, RawBody: raw},
				Parser:  tc.parser,
			}

			_, err = dir.HandleRequest(ctx, reqCtx, parsed.Body)
			require.NoError(t, err)
			require.True(t, producer.called)
			for _, field := range reqcommon.ExternalTextRouteSanitizedFields {
				require.True(t, producer.seenKeys[field], "trusted caller field %s must be preserved", field)
			}
			require.False(t, parsed.Body.Mutated, "trusted caller request should not force re-marshaling")
			require.NoError(t, promtestutil.GatherAndCompare(ctrlmetrics.Registry, strings.NewReader(""), eppBodyFieldsSanitizedMetric))
		})
	}
}

func TestDirector_RejectPolicyAlsoRejectsKVTransferParams(t *testing.T) {
	metrics.Register()
	metrics.Reset()

	dir, ctx := newSinglePodDirector(t, newSanitizeScheduleResult())
	dir.requestControlPlugins = *NewConfig().
		WithAdmissionPlugins(newMockAdmissionPlugin("admit", nil)).
		WithBodyFieldsSanitizationPolicy(reqcommon.BodyFieldsSanitizationPolicyReject)

	parser := openai.NewOpenAIParser()
	raw := []byte(`{"model":"llama-3-8b","messages":[{"role":"user","content":"hi"}],"kv_transfer_params":{"do_remote_prefill":true}}`)
	headers := map[string]string{":path": reqcommon.PathChatCompletions}
	parsed, err := parser.ParseRequest(ctx, raw, headers)
	require.NoError(t, err)
	reqCtx := &RequestContext{
		Request: &Request{ID: "req-kv", Headers: headers, RawBody: raw},
		Parser:  parser,
	}

	_, err = dir.HandleRequest(ctx, reqCtx, parsed.Body)
	var reqErr errcommon.Error
	require.ErrorAs(t, err, &reqErr)
	require.Equal(t, errcommon.BadRequest, reqErr.Code)
	require.Contains(t, reqErr.Msg, reqcommon.FieldKVTransferParams)
}

func TestDirector_RejectPolicyRejectsBootstrapPort(t *testing.T) {
	metrics.Register()

	raw := []byte(`{"model":"llama-3-8b","messages":[{"role":"user","content":"hi"}],"bootstrap_port":8998}`)
	_, _, err := handleSanitizeRequest(t, NewConfig().WithBodyFieldsSanitizationPolicy(reqcommon.BodyFieldsSanitizationPolicyReject),
		openai.NewOpenAIParser(), reqcommon.PathChatCompletions, raw)

	var reqErr errcommon.Error
	require.ErrorAs(t, err, &reqErr)
	require.Equal(t, errcommon.BadRequest, reqErr.Code)
	require.Contains(t, reqErr.Msg, reqcommon.FieldBootstrapPort)
	wantMetric := `
# HELP llm_d_epp_body_fields_sanitized_total [ALPHA] Total number of external text-route requests where client-supplied prompt token, fingerprint, KV transfer, or EC transfer fields were stripped or rejected.
# TYPE llm_d_epp_body_fields_sanitized_total counter
llm_d_epp_body_fields_sanitized_total{action="rejected",component="epp",route="` + reqcommon.APITypeChatCompletions.String() + `"} 1
`
	require.NoError(t, promtestutil.GatherAndCompare(ctrlmetrics.Registry, strings.NewReader(wantMetric), eppBodyFieldsSanitizedMetric))
}

// handleSanitizeRequest parses raw with parser and runs it through a
// single-pod Director that uses cfg.
func handleSanitizeRequest(t *testing.T, cfg *Config, parser fwkrh.Parser, path string, raw []byte) (*RequestContext, *fwkrequest.InferenceRequestBody, error) {
	t.Helper()
	metrics.Reset()
	dir, ctx := newSinglePodDirector(t, newSanitizeScheduleResult())
	dir.requestControlPlugins = *cfg.WithAdmissionPlugins(newMockAdmissionPlugin("admit", nil))

	headers := map[string]string{":path": path}
	parsed, err := parser.ParseRequest(ctx, raw, headers)
	require.NoError(t, err)
	reqCtx := &RequestContext{
		Request: &Request{ID: "req-sanitize", Headers: headers, RawBody: raw},
		Parser:  parser,
	}
	_, err = dir.HandleRequest(ctx, reqCtx, parsed.Body)
	return reqCtx, parsed.Body, err
}

func forwardedBody(t *testing.T, reqCtx *RequestContext) map[string]any {
	t.Helper()
	var out map[string]any
	require.NoError(t, json.Unmarshal(reqCtx.Request.RawBody, &out))
	return out
}

func requireNoSanitizeMetric(t *testing.T) {
	t.Helper()
	require.NoError(t, promtestutil.GatherAndCompare(ctrlmetrics.Registry, strings.NewReader(""), eppBodyFieldsSanitizedMetric))
}

// A dedicated token route keeps the client token IDs, because sending them is
// the purpose of the route. It drops kv_transfer_params and the SGLang
// bootstrap fields, which only the Coordinator, the EPP plugins, and the
// sidecar may write.
func TestDirector_TokenRoutesKeepTokenIDsAndDropKVTransferParams(t *testing.T) {
	metrics.Register()

	const clientKV = `,"kv_transfer_params":{"do_remote_prefill":true},"bootstrap_host":"10.0.0.66","bootstrap_port":8998,"bootstrap_room":7`
	cases := []struct {
		name      string
		path      string
		parser    fwkrh.Parser
		body      string // without the closing brace, so a subtest can append clientKV
		keptField string
	}{
		{
			name:      "vLLM HTTP generate",
			path:      reqcommon.PathVLLMGenerate,
			parser:    vllmhttp.NewVllmHTTPParser(),
			body:      `{"model":"llama-3-8b","token_ids":[1,2,3],"prompt_token_ids":[1,2,3]`,
			keptField: reqcommon.FieldPromptTokenIDs,
		},
		{
			name:      "SGLang HTTP generate",
			path:      reqcommon.PathSGLangGenerate,
			parser:    sglanghttp.NewSGLangHTTPParser(),
			body:      `{"model":"llama-3-8b","input_ids":[10,20,30]`,
			keptField: reqcommon.FieldInputIDs,
		},
		{
			name:      "SGLang HTTP batched text generate",
			path:      reqcommon.PathSGLangGenerate,
			parser:    sglanghttp.NewSGLangHTTPParser(),
			body:      `{"model":"llama-3-8b","text":["one","two"]`,
			keptField: reqcommon.FieldText,
		},
		{
			name:      "SGLang HTTP batched input_ids generate",
			path:      reqcommon.PathSGLangGenerate,
			parser:    sglanghttp.NewSGLangHTTPParser(),
			body:      `{"model":"llama-3-8b","input_ids":[[10,20],[30]]`,
			keptField: reqcommon.FieldInputIDs,
		},
		{
			name:      "token-array completions",
			path:      reqcommon.PathCompletions,
			parser:    openai.NewOpenAIParser(),
			body:      `{"model":"llama-3-8b","prompt":[1,2,3],"prompt_token_ids":[1,2,3]`,
			keptField: reqcommon.FieldPromptTokenIDs,
		},
		{
			name:      "batch token-array completions",
			path:      reqcommon.PathCompletions,
			parser:    openai.NewOpenAIParser(),
			body:      `{"model":"llama-3-8b","prompt":[[1,2],[3,4]],"prompt_token_ids":[1,2]`,
			keptField: reqcommon.FieldPromptTokenIDs,
		},
	}

	for _, tc := range cases {
		for _, policy := range []reqcommon.BodyFieldsSanitizationPolicy{
			reqcommon.BodyFieldsSanitizationPolicyStrip,
			reqcommon.BodyFieldsSanitizationPolicyReject,
		} {
			t.Run(tc.name+"/"+string(policy)+" mode drops client kv_transfer_params and keeps token IDs", func(t *testing.T) {
				cfg := NewConfig().WithBodyFieldsSanitizationPolicy(policy)
				reqCtx, body, err := handleSanitizeRequest(t, cfg, tc.parser, tc.path, []byte(tc.body+clientKV+"}"))

				require.NoError(t, err, "a token route drops the field and never returns 400")
				require.True(t, body.Mutated)
				out := forwardedBody(t, reqCtx)
				require.NotContains(t, out, reqcommon.FieldKVTransferParams)
				require.NotContains(t, out, reqcommon.FieldBootstrapHost)
				require.NotContains(t, out, reqcommon.FieldBootstrapPort)
				require.NotContains(t, out, reqcommon.FieldBootstrapRoom)
				require.Contains(t, out, tc.keptField)
				requireNoSanitizeMetric(t)
			})
		}

		t.Run(tc.name+"/request without kv_transfer_params forwards the original bytes", func(t *testing.T) {
			raw := []byte(tc.body + "}")
			reqCtx, body, err := handleSanitizeRequest(t, NewConfig(), tc.parser, tc.path, raw)

			require.NoError(t, err)
			require.False(t, body.Mutated)
			require.Equal(t, raw, reqCtx.Request.RawBody)
			requireNoSanitizeMetric(t)
		})

		t.Run(tc.name+"/trustCaller policy keeps kv_transfer_params", func(t *testing.T) {
			raw := []byte(tc.body + clientKV + "}")
			reqCtx, body, err := handleSanitizeRequest(t, NewConfig().WithBodyFieldsSanitizationPolicy(reqcommon.BodyFieldsSanitizationPolicyTrustCaller), tc.parser, tc.path, raw)

			require.NoError(t, err)
			require.False(t, body.Mutated)
			require.Equal(t, raw, reqCtx.Request.RawBody)
		})
	}
}

// A render request goes to the render endpoint and not to a model server, so
// the director does not sanitize it.
func TestDirector_RenderRequestIsNotSanitized(t *testing.T) {
	metrics.Register()

	raw := []byte(`{"model":"llama-3-8b","messages":[{"role":"user","content":"hi"}],"prompt_token_ids":[1,2,3],"kv_transfer_params":{"do_remote_prefill":true}}`)
	for _, policy := range []reqcommon.BodyFieldsSanitizationPolicy{
		reqcommon.BodyFieldsSanitizationPolicyStrip,
		reqcommon.BodyFieldsSanitizationPolicyReject,
	} {
		cfg := NewConfig().WithBodyFieldsSanitizationPolicy(policy)
		reqCtx, body, err := handleSanitizeRequest(t, cfg, openai.NewOpenAIParser(), "/v1/chat/completions/render", raw)

		require.NoError(t, err)
		require.False(t, body.Mutated)
		require.Equal(t, raw, reqCtx.Request.RawBody)
		requireNoSanitizeMetric(t)
	}
}

// A JSON parser decodes an escaped key and keeps the last of two equal keys.
// The model server does the same, so the director must match the decoded key
// and must not forward either copy.
func TestDirector_StripsEscapedAndDuplicateKeys(t *testing.T) {
	metrics.Register()

	cases := map[string]string{
		"escaped key":   `"kv_transfer_\u0070arams":{"do_remote_prefill":true}`,
		"duplicate key": `"kv_transfer_params":{"do_remote_prefill":true},"kv_transfer_params":{"do_remote_decode":true}`,
	}
	for name, field := range cases {
		t.Run(name, func(t *testing.T) {
			raw := []byte(`{"model":"llama-3-8b","messages":[{"role":"user","content":"hi"}],` + field + `}`)
			reqCtx, _, err := handleSanitizeRequest(t, NewConfig(), openai.NewOpenAIParser(), reqcommon.PathChatCompletions, raw)

			require.NoError(t, err)
			require.NotContains(t, string(reqCtx.Request.RawBody), "do_remote")
			require.NotContains(t, forwardedBody(t, reqCtx), reqcommon.FieldKVTransferParams)
		})
	}
}

// The Vertex AI parser keeps a text request as a proto that wraps the JSON
// body. The director cannot strip a field from it, so it rejects the request
// under both settings and does not forward the field.
func TestDirector_VertexAITextRequestWithForbiddenFieldIsRejected(t *testing.T) {
	metrics.Register()

	const service = "/google.cloud.aiplatform.v1beta1.PredictionService/"
	cases := []struct {
		name      string
		path      string
		wantRoute string
		json      string // without the closing brace, so a subtest can append a field
		wrap      func(json []byte) proto.Message
	}{
		{
			name:      "ChatCompletions",
			path:      service + "ChatCompletions",
			wantRoute: reqcommon.APITypeChatCompletions.String(),
			json:      `{"model":"llama-3-8b","messages":[{"role":"user","content":"hi"}]`,
			wrap: func(json []byte) proto.Message {
				return &aiplatformpb.ChatCompletionsRequest{HttpBody: &httpbody.HttpBody{Data: json}}
			},
		},
		{
			name:      "RawPredict",
			path:      service + "RawPredict",
			wantRoute: reqcommon.APITypeResponses.String(),
			json:      `{"model":"llama-3-8b","input":"hi"`,
			wrap: func(json []byte) proto.Message {
				return &aiplatformpb.RawPredictRequest{HttpBody: &httpbody.HttpBody{Data: json}}
			},
		},
	}
	frame := func(t *testing.T, msg proto.Message) []byte {
		t.Helper()
		framed, err := grpcframe.MarshalProto(msg)
		require.NoError(t, err)
		return framed
	}

	for _, tc := range cases {
		forbidden := map[string]string{
			"prompt_token_ids":           `,"prompt_token_ids":[1,2,3]`,
			"kv_transfer_params":         `,"kv_transfer_params":{"do_remote_prefill":true}`,
			"escaped kv_transfer_params": `,"kv_transfer_\u0070arams":{"do_remote_prefill":true}`,
			"nested kv_transfer_params":  `,"vllm_xargs":{"kv_transfer_params":{"do_remote_prefill":true}}`,
		}
		for fieldName, field := range forbidden {
			for _, policy := range []reqcommon.BodyFieldsSanitizationPolicy{
				reqcommon.BodyFieldsSanitizationPolicyStrip,
				reqcommon.BodyFieldsSanitizationPolicyReject,
			} {
				t.Run(tc.name+"/"+fieldName+"/"+string(policy)+" mode returns 400", func(t *testing.T) {
					raw := frame(t, tc.wrap([]byte(tc.json+field+"}")))
					cfg := NewConfig().WithBodyFieldsSanitizationPolicy(policy)
					_, _, err := handleSanitizeRequest(t, cfg, vertexai.NewVertexAIParser(), tc.path, raw)

					var reqErr errcommon.Error
					require.ErrorAs(t, err, &reqErr)
					require.Equal(t, errcommon.BadRequest, reqErr.Code)
					wantMetric := `
# HELP llm_d_epp_body_fields_sanitized_total [ALPHA] Total number of external text-route requests where client-supplied prompt token, fingerprint, KV transfer, or EC transfer fields were stripped or rejected.
# TYPE llm_d_epp_body_fields_sanitized_total counter
llm_d_epp_body_fields_sanitized_total{action="rejected",component="epp",route="` + tc.wantRoute + `"} 1
`
					require.NoError(t, promtestutil.GatherAndCompare(ctrlmetrics.Registry, strings.NewReader(wantMetric), eppBodyFieldsSanitizedMetric))
				})
			}
		}

		t.Run(tc.name+"/request without a forbidden field forwards the original bytes", func(t *testing.T) {
			raw := frame(t, tc.wrap([]byte(tc.json+"}")))
			reqCtx, body, err := handleSanitizeRequest(t, NewConfig().WithBodyFieldsSanitizationPolicy(reqcommon.BodyFieldsSanitizationPolicyReject), vertexai.NewVertexAIParser(), tc.path, raw)

			require.NoError(t, err)
			require.False(t, body.Mutated)
			require.Equal(t, raw, reqCtx.Request.RawBody)
			requireNoSanitizeMetric(t)
		})

		t.Run(tc.name+"/trustCaller policy forwards the original bytes", func(t *testing.T) {
			raw := frame(t, tc.wrap([]byte(tc.json+`,"kv_transfer_params":{"do_remote_prefill":true}}`)))
			reqCtx, body, err := handleSanitizeRequest(t, NewConfig().WithBodyFieldsSanitizationPolicy(reqcommon.BodyFieldsSanitizationPolicyTrustCaller), vertexai.NewVertexAIParser(), tc.path, raw)

			require.NoError(t, err)
			require.False(t, body.Mutated)
			require.Equal(t, raw, reqCtx.Request.RawBody)
			requireNoSanitizeMetric(t)
		})
	}
}

func TestDirector_CleanExternalTextRequestLeavesRawBodyUnmutated(t *testing.T) {
	metrics.Register()
	metrics.Reset()

	dir, ctx := newSinglePodDirector(t, newSanitizeScheduleResult())
	dir.requestControlPlugins = *NewConfig().
		WithAdmissionPlugins(newMockAdmissionPlugin("admit", nil)).
		WithBodyFieldsSanitizationPolicy(reqcommon.BodyFieldsSanitizationPolicyReject)

	parser := openai.NewOpenAIParser()
	raw := []byte(`{"model":"llama-3-8b","messages":[{"role":"user","content":"hello"}]}`)
	headers := map[string]string{":path": reqcommon.PathChatCompletions}
	parsed, err := parser.ParseRequest(ctx, raw, headers)
	require.NoError(t, err)
	reqCtx := &RequestContext{
		Request: &Request{ID: "req-clean", Headers: headers, RawBody: raw},
		Parser:  parser,
	}

	_, err = dir.HandleRequest(ctx, reqCtx, parsed.Body)
	require.NoError(t, err)
	require.False(t, parsed.Body.Mutated)
	require.Equal(t, raw, reqCtx.Request.RawBody)
	require.NoError(t, promtestutil.GatherAndCompare(ctrlmetrics.Registry, strings.NewReader(""), eppBodyFieldsSanitizedMetric))
}

// A vLLM worker also reads kv_transfer_params and ec_transfer_params from
// vllm_xargs and from sampling_params, so the director drops those copies with
// the top-level fields.
func TestDirector_DropsNestedTransferParams(t *testing.T) {
	metrics.Register()

	const clientKV = `"kv_transfer_params":{"do_remote_prefill":true},"ec_transfer_params":{"image":[]},"kv_cache_report_mode":"full"`
	tests := []struct {
		name       string
		path       string
		parser     fwkrh.Parser
		body       string
		parent     string
		wantParent string
		keptField  string
	}{
		{
			name:       "vllm_generate_extra_args",
			path:       reqcommon.PathVLLMGenerate,
			parser:     vllmhttp.NewVllmHTTPParser(),
			body:       `{"model":"llama-3-8b","token_ids":[1,2,3],"sampling_params":{"max_tokens":4,"extra_args":{` + clientKV + `,"k":"v"}}}`,
			parent:     reqcommon.FieldSamplingParams,
			wantParent: `{"max_tokens":4,"extra_args":{"k":"v"}}`,
			keptField:  "token_ids",
		},
		{
			name:       "vllm_generate_vllm_xargs",
			path:       reqcommon.PathVLLMGenerate,
			parser:     vllmhttp.NewVllmHTTPParser(),
			body:       `{"model":"llama-3-8b","token_ids":[1,2,3],"sampling_params":{"max_tokens":4,"vllm_xargs":{` + clientKV + `,"k":"v"}}}`,
			parent:     reqcommon.FieldSamplingParams,
			wantParent: `{"max_tokens":4,"vllm_xargs":{"k":"v"}}`,
			keptField:  "token_ids",
		},
		{
			name:       "token_array_completions_vllm_xargs",
			path:       reqcommon.PathCompletions,
			parser:     openai.NewOpenAIParser(),
			body:       `{"model":"llama-3-8b","prompt":[1,2,3],"vllm_xargs":{` + clientKV + `,"k":"v"}}`,
			parent:     reqcommon.FieldVLLMXArgs,
			wantParent: `{"k":"v"}`,
			keptField:  reqcommon.FieldPrompt,
		},
		{
			name:       "chat_completions_vllm_xargs",
			path:       reqcommon.PathChatCompletions,
			parser:     openai.NewOpenAIParser(),
			body:       `{"model":"llama-3-8b","messages":[{"role":"user","content":"hi"}],"vllm_xargs":{` + clientKV + `,"k":"v"}}`,
			parent:     reqcommon.FieldVLLMXArgs,
			wantParent: `{"k":"v"}`,
			keptField:  "messages",
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			reqCtx, body, err := handleSanitizeRequest(t, NewConfig(), tc.parser, tc.path, []byte(tc.body))

			require.NoError(t, err)
			require.True(t, body.Mutated)
			out := forwardedBody(t, reqCtx)
			require.Contains(t, out, tc.keptField)
			parent, err := json.Marshal(out[tc.parent])
			require.NoError(t, err)
			require.JSONEq(t, tc.wantParent, string(parent))
		})

		t.Run(tc.name+"/trust_caller_fields", func(t *testing.T) {
			raw := []byte(tc.body)
			reqCtx, body, err := handleSanitizeRequest(t, NewConfig().WithBodyFieldsSanitizationPolicy(reqcommon.BodyFieldsSanitizationPolicyTrustCaller), tc.parser, tc.path, raw)

			require.NoError(t, err)
			require.False(t, body.Mutated)
			require.Equal(t, raw, reqCtx.Request.RawBody)
		})
	}
}

func TestDirector_RejectPolicyRejectsNestedKVTransferParams(t *testing.T) {
	metrics.Register()

	raw := []byte(`{"model":"llama-3-8b","messages":[{"role":"user","content":"hi"}],"vllm_xargs":{"kv_transfer_params":{"do_remote_prefill":true}}}`)
	_, _, err := handleSanitizeRequest(t, NewConfig().WithBodyFieldsSanitizationPolicy(reqcommon.BodyFieldsSanitizationPolicyReject), openai.NewOpenAIParser(), reqcommon.PathChatCompletions, raw)

	var reqErr errcommon.Error
	require.ErrorAs(t, err, &reqErr)
	require.Equal(t, errcommon.BadRequest, reqErr.Code)
	require.Contains(t, reqErr.Msg, "vllm_xargs.kv_transfer_params")
}

func TestDirector_SanitizesKVCacheReportMode(t *testing.T) {
	metrics.Register()

	routes := []struct {
		name      string
		path      string
		parser    fwkrh.Parser
		body      string
		wantField string
		checkKey  string
	}{
		{
			name:      "chat_completions_vllm_xargs",
			path:      reqcommon.PathChatCompletions,
			parser:    openai.NewOpenAIParser(),
			body:      `{"model":"llama-3-8b","messages":[{"role":"user","content":"hi"}],"vllm_xargs":{"kv_cache_report_mode":"full","k":"v"}}`,
			wantField: "vllm_xargs.kv_cache_report_mode",
			checkKey:  reqcommon.FieldVLLMXArgs,
		},
		{
			name:      "string_completions_vllm_xargs",
			path:      reqcommon.PathCompletions,
			parser:    openai.NewOpenAIParser(),
			body:      `{"model":"llama-3-8b","prompt":"hello","vllm_xargs":{"kv_cache_report_mode":"full","k":"v"}}`,
			wantField: "vllm_xargs.kv_cache_report_mode",
			checkKey:  reqcommon.FieldVLLMXArgs,
		},
		{
			name:      "chat_completions_escaped_key",
			path:      reqcommon.PathChatCompletions,
			parser:    openai.NewOpenAIParser(),
			body:      "{\"model\":\"llama-3-8b\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"vllm_xargs\":{\"kv_cache_re\\u0070ort_mode\":\"full\",\"k\":\"v\"}}",
			wantField: "vllm_xargs.kv_cache_report_mode",
			checkKey:  reqcommon.FieldVLLMXArgs,
		},
		{
			name:      "chat_completions_duplicate_key",
			path:      reqcommon.PathChatCompletions,
			parser:    openai.NewOpenAIParser(),
			body:      `{"model":"llama-3-8b","messages":[{"role":"user","content":"hi"}],"vllm_xargs":{"kv_cache_report_mode":"default","kv_cache_report_mode":"full","k":"v"}}`,
			wantField: "vllm_xargs.kv_cache_report_mode",
			checkKey:  reqcommon.FieldVLLMXArgs,
		},
	}

	for _, tc := range routes {
		t.Run(tc.name+"_strip", func(t *testing.T) {
			reqCtx, body, err := handleSanitizeRequest(t, NewConfig(), tc.parser, tc.path, []byte(tc.body))

			require.NoError(t, err)
			require.True(t, body.Mutated)
			out := forwardedBody(t, reqCtx)
			parent, err := json.Marshal(out[tc.checkKey])
			require.NoError(t, err)
			require.JSONEq(t, `{"k":"v"}`, string(parent))
		})

		t.Run(tc.name+"_reject", func(t *testing.T) {
			_, _, err := handleSanitizeRequest(t, NewConfig().WithBodyFieldsSanitizationPolicy(reqcommon.BodyFieldsSanitizationPolicyReject), tc.parser, tc.path, []byte(tc.body))

			var reqErr errcommon.Error
			require.ErrorAs(t, err, &reqErr)
			require.Equal(t, errcommon.BadRequest, reqErr.Code)
			require.Contains(t, reqErr.Msg, tc.wantField)
		})

		t.Run(tc.name+"_trust_caller", func(t *testing.T) {
			raw := []byte(tc.body)
			reqCtx, body, err := handleSanitizeRequest(t, NewConfig().WithBodyFieldsSanitizationPolicy(reqcommon.BodyFieldsSanitizationPolicyTrustCaller), tc.parser, tc.path, raw)

			require.NoError(t, err)
			require.False(t, body.Mutated)
			require.Equal(t, raw, reqCtx.Request.RawBody)
		})
	}
}

func TestDirector_TokenRoutesDropECTransferParams(t *testing.T) {
	metrics.Register()

	const clientEC = `,"ec_transfer_params":{"image":[]}`
	tests := []struct {
		name      string
		path      string
		parser    fwkrh.Parser
		body      string // without the closing brace, so the test can append clientEC
		keptField string
	}{
		{
			name:      "vllm_generate",
			path:      reqcommon.PathVLLMGenerate,
			parser:    vllmhttp.NewVllmHTTPParser(),
			body:      `{"model":"llama-3-8b","token_ids":[1,2,3]`,
			keptField: "token_ids",
		},
		{
			name:      "token_array_completions",
			path:      reqcommon.PathCompletions,
			parser:    openai.NewOpenAIParser(),
			body:      `{"model":"llama-3-8b","prompt":[1,2,3]`,
			keptField: reqcommon.FieldPrompt,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			reqCtx, body, err := handleSanitizeRequest(t, NewConfig(), tc.parser, tc.path, []byte(tc.body+clientEC+"}"))

			require.NoError(t, err)
			require.True(t, body.Mutated)
			out := forwardedBody(t, reqCtx)
			require.NotContains(t, out, reqcommon.FieldECTransferParams)
			require.Contains(t, out, tc.keptField)
			requireNoSanitizeMetric(t)
		})

		t.Run(tc.name+"/trust_caller_fields", func(t *testing.T) {
			raw := []byte(tc.body + clientEC + "}")
			reqCtx, body, err := handleSanitizeRequest(t, NewConfig().WithBodyFieldsSanitizationPolicy(reqcommon.BodyFieldsSanitizationPolicyTrustCaller), tc.parser, tc.path, raw)

			require.NoError(t, err)
			require.False(t, body.Mutated)
			require.Equal(t, raw, reqCtx.Request.RawBody)
		})
	}
}

func TestDirector_RejectPolicyRejectsECTransferParams(t *testing.T) {
	metrics.Register()

	tests := []struct {
		name      string
		field     string
		wantField string
	}{
		{name: "top_level", field: `"ec_transfer_params":{"image":[]}`, wantField: `"ec_transfer_params"`},
		{name: "vllm_xargs", field: `"vllm_xargs":{"ec_transfer_params":{"image":[]}}`, wantField: "vllm_xargs.ec_transfer_params"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			raw := []byte(`{"model":"llama-3-8b","messages":[{"role":"user","content":"hi"}],` + tc.field + `}`)
			_, _, err := handleSanitizeRequest(t, NewConfig().WithBodyFieldsSanitizationPolicy(reqcommon.BodyFieldsSanitizationPolicyReject), openai.NewOpenAIParser(), reqcommon.PathChatCompletions, raw)

			var reqErr errcommon.Error
			require.ErrorAs(t, err, &reqErr)
			require.Equal(t, errcommon.BadRequest, reqErr.Code)
			require.Contains(t, reqErr.Msg, tc.wantField)
		})
	}
}

func TestDirector_CompletionsDuplicateAndCaseVariantPromptCannotBypassSanitization(t *testing.T) {
	metrics.Register()

	cases := []struct {
		name string
		raw  string
	}{
		{
			name: "token array prompt overwritten by string prompt",
			raw:  `{"model":"llama-3-8b","prompt":[1,2,3],"prompt":"hello","prompt_token_ids":[9,9,9]}`,
		},
		{
			name: "token array prompt overwritten by null with prompt_embeds",
			raw:  `{"model":"llama-3-8b","prompt":[1,2,3],"prompt":null,"prompt_embeds":"AAAA","prompt_token_ids":[9,9,9]}`,
		},
		{
			name: "string prompt followed by uppercase PROMPT token array",
			raw:  `{"model":"llama-3-8b","prompt":"hello","PROMPT":[1,2,3],"prompt_token_ids":[9,9,9]}`,
		},
		{
			name: "prompt_embeds with uppercase PROMPT token array",
			raw:  `{"model":"llama-3-8b","PROMPT":[1,2,3],"prompt_embeds":"AAAA","prompt_token_ids":[9,9,9]}`,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name+"/strip", func(t *testing.T) {
			reqCtx, body, err := handleSanitizeRequest(t, NewConfig(), openai.NewOpenAIParser(), reqcommon.PathCompletions, []byte(tc.raw))

			require.NoError(t, err)
			require.Empty(t, body.Completions.Prompt.TokenIDs)
			require.True(t, body.Mutated)
			out := forwardedBody(t, reqCtx)
			require.NotContains(t, out, reqcommon.FieldPromptTokenIDs)
		})

		t.Run(tc.name+"/reject", func(t *testing.T) {
			_, _, err := handleSanitizeRequest(t, NewConfig().WithBodyFieldsSanitizationPolicy(reqcommon.BodyFieldsSanitizationPolicyReject), openai.NewOpenAIParser(), reqcommon.PathCompletions, []byte(tc.raw))

			var reqErr errcommon.Error
			require.ErrorAs(t, err, &reqErr)
			require.Equal(t, errcommon.BadRequest, reqErr.Code)
			require.Contains(t, reqErr.Msg, reqcommon.FieldPromptTokenIDs)
		})
	}
}

func TestDirector_OtherPayloadMapRoutesDropTransferParams(t *testing.T) {
	metrics.Register()

	const clientTransfer = `,"kv_transfer_params":{"remote_prefiller":"10.0.0.1:8000"},"ec_transfer_params":{"image":[]},"vllm_xargs":{"kv_transfer_params":{"do_remote_prefill":true},"kv_cache_report_mode":"full","keep":1}`
	routes := []struct {
		name   string
		path   string
		parser fwkrh.Parser
		body   string // without closing brace
	}{
		{
			name:   "audio_speech",
			path:   reqcommon.PathAudioSpeech,
			parser: openai.NewOpenAIParser(),
			body:   `{"model":"tts-1","input":"hello","voice":"alloy"`,
		},
		{
			name:   "embeddings",
			path:   "/v1/embeddings",
			parser: openai.NewOpenAIParser(),
			body:   `{"model":"embed-1","input":"hello"`,
		},
		{
			name:   "audio_generate",
			path:   "/v1/audio/generate",
			parser: openai.NewOpenAIParser(),
			body:   `{"model":"audio-1","input":"rain"`,
		},
		{
			name:   "images_generations",
			path:   "/v1/images/generations",
			parser: openai.NewOpenAIParser(),
			body:   `{"model":"img-1","prompt":"sunset"`,
		},
		{
			name:   "conversations",
			path:   "/v1/conversations",
			parser: openai.NewOpenAIParser(),
			body:   `{"model":"llama-3-8b","items":[{"type":"message","role":"user","content":"hi"}]`,
		},
		{
			name:   "messages_count_tokens",
			path:   "/v1/messages/count_tokens",
			parser: anthropic.NewAnthropicParser(),
			body:   `{"model":"claude-3","messages":[{"role":"user","content":"hi"}]`,
		},
	}

	for _, tc := range routes {
		t.Run(tc.name+"/drops_transfer_params", func(t *testing.T) {
			reqCtx, body, err := handleSanitizeRequest(t, NewConfig(), tc.parser, tc.path, []byte(tc.body+clientTransfer+"}"))

			require.NoError(t, err)
			require.True(t, body.Mutated)
			out := forwardedBody(t, reqCtx)
			require.NotContains(t, out, reqcommon.FieldKVTransferParams)
			require.NotContains(t, out, reqcommon.FieldECTransferParams)
			xargs, ok := out[reqcommon.FieldVLLMXArgs].(map[string]any)
			require.True(t, ok)
			require.NotContains(t, xargs, reqcommon.FieldKVTransferParams)
			require.NotContains(t, xargs, reqcommon.FieldKVCacheReportMode)
			require.Equal(t, float64(1), xargs["keep"])
			requireNoSanitizeMetric(t)
		})

		t.Run(tc.name+"/clean_request_unchanged", func(t *testing.T) {
			raw := []byte(tc.body + "}")
			reqCtx, body, err := handleSanitizeRequest(t, NewConfig(), tc.parser, tc.path, raw)

			require.NoError(t, err)
			require.False(t, body.Mutated)
			require.Equal(t, raw, reqCtx.Request.RawBody)
		})
	}
}

func TestDirector_UnsanitizedBodyHeaderOverridesTrustCallerPolicy(t *testing.T) {
	metrics.Register()

	runWithHeaders := func(t *testing.T, parser fwkrh.Parser, path string, extraHeaders map[string]string, raw []byte) (*RequestContext, *fwkrequest.InferenceRequestBody, error) {
		t.Helper()
		metrics.Reset()
		dir, ctx := newSinglePodDirector(t, newSanitizeScheduleResult())
		dir.requestControlPlugins = *NewConfig().
			WithAdmissionPlugins(newMockAdmissionPlugin("admit", nil)).
			WithBodyFieldsSanitizationPolicy(reqcommon.BodyFieldsSanitizationPolicyTrustCaller)

		headers := map[string]string{":path": path}
		for k, v := range extraHeaders {
			headers[k] = v
		}
		parsed, err := parser.ParseRequest(ctx, raw, headers)
		require.NoError(t, err)
		reqCtx := &RequestContext{
			Request: &Request{ID: "req-passthrough", Headers: headers, RawBody: raw},
			Parser:  parser,
		}
		_, err = dir.HandleRequest(ctx, reqCtx, parsed.Body)
		return reqCtx, parsed.Body, err
	}

	passthroughHeaders := map[string]string{reqcommon.UnsanitizedBodyHeaderKey: "true"}

	t.Run("text route strips client fields when marked unsanitized", func(t *testing.T) {
		raw := []byte(`{"model":"llama-3-8b","messages":[{"role":"user","content":"hi"}],"prompt_token_ids":[1,2,3],"kv_transfer_params":{"do_remote_prefill":true}}`)
		reqCtx, body, err := runWithHeaders(t, openai.NewOpenAIParser(), reqcommon.PathChatCompletions, passthroughHeaders, raw)

		require.NoError(t, err)
		require.True(t, body.Mutated)
		out := forwardedBody(t, reqCtx)
		require.NotContains(t, out, reqcommon.FieldPromptTokenIDs)
		require.NotContains(t, out, reqcommon.FieldKVTransferParams)
	})

	t.Run("false header value still trusts caller", func(t *testing.T) {
		raw := []byte(`{"model":"llama-3-8b","messages":[{"role":"user","content":"hi"}],"kv_transfer_params":{"do_remote_prefill":true}}`)
		reqCtx, body, err := runWithHeaders(t, openai.NewOpenAIParser(), reqcommon.PathChatCompletions, map[string]string{reqcommon.UnsanitizedBodyHeaderKey: "false"}, raw)

		require.NoError(t, err)
		require.False(t, body.Mutated)
		require.Equal(t, raw, reqCtx.Request.RawBody)
	})

	t.Run("non-render payload routes drop transfer params when marked unsanitized", func(t *testing.T) {
		for _, tc := range []struct {
			name   string
			path   string
			parser fwkrh.Parser
			raw    string
		}{
			{
				name:   "sglang_generate",
				path:   reqcommon.PathSGLangGenerate,
				parser: sglanghttp.NewSGLangHTTPParser(),
				raw:    `{"input_ids":[1,2,3],"kv_transfer_params":{"do_remote_prefill":true}}`,
			},
			{
				name:   "embeddings",
				path:   "/v1/embeddings",
				parser: openai.NewOpenAIParser(),
				raw:    `{"model":"embed-1","input":"hello","kv_transfer_params":{"remote_prefiller":"10.0.0.1:8000"}}`,
			},
		} {
			t.Run(tc.name, func(t *testing.T) {
				reqCtx, body, err := runWithHeaders(t, tc.parser, tc.path, passthroughHeaders, []byte(tc.raw))

				require.NoError(t, err)
				require.True(t, body.Mutated)
				out := forwardedBody(t, reqCtx)
				require.NotContains(t, out, reqcommon.FieldKVTransferParams)
			})
		}
	})

	t.Run("vertex ai gRPC text route rejects forbidden field when marked unsanitized", func(t *testing.T) {
		payload := []byte(`{"model":"llama-3-8b","messages":[{"role":"user","content":"hi"}],"prompt_token_ids":[1,2,3]}`)
		msg := &aiplatformpb.ChatCompletionsRequest{
			Endpoint: "projects/p/locations/l/endpoints/e",
			HttpBody: &httpbody.HttpBody{ContentType: reqcommon.ContentTypeJSON, Data: payload},
		}
		framed, err := grpcframe.MarshalProto(msg)
		require.NoError(t, err)

		_, _, err = runWithHeaders(t, vertexai.NewVertexAIParser(), "/google.cloud.aiplatform.v1beta1.PredictionService/ChatCompletions", passthroughHeaders, framed)

		var reqErr errcommon.Error
		require.ErrorAs(t, err, &reqErr)
		require.Equal(t, errcommon.BadRequest, reqErr.Code)
		require.Contains(t, reqErr.Msg, reqcommon.FieldPromptTokenIDs)
	})
}

const (
	testTrustedCallerKey1 = "test-shared-secret-key-000000001"
	testTrustedCallerKey2 = "test-shared-secret-key-000000002"
)

func TestDirector_TrustedCallerAuthPreservesSignedRequests(t *testing.T) {
	metrics.Register()

	oldKey := []byte(testTrustedCallerKey1)
	newKey := []byte(testTrustedCallerKey2)
	verifier, err := reqcommon.NewTrustedCallerAuth([][]byte{newKey, oldKey}, 60*time.Second)
	require.NoError(t, err)
	newSigner, err := reqcommon.NewTrustedCallerAuth([][]byte{newKey}, 60*time.Second)
	require.NoError(t, err)
	oldSigner, err := reqcommon.NewTrustedCallerAuth([][]byte{oldKey}, 60*time.Second)
	require.NoError(t, err)

	vertexMsg := &aiplatformpb.ChatCompletionsRequest{
		Endpoint: "projects/p/locations/l/endpoints/e",
		HttpBody: &httpbody.HttpBody{
			ContentType: reqcommon.ContentTypeJSON,
			Data:        []byte(`{"model":"llama-3-8b","messages":[{"role":"user","content":"hi"}],"kv_transfer_params":{"do_remote_prefill":true}}`),
		},
	}
	vertexFramed, err := grpcframe.MarshalProto(vertexMsg)
	require.NoError(t, err)

	vllmTransfer, err := structpb.NewStruct(map[string]any{"do_remote_prefill": true})
	require.NoError(t, err)
	vllmFramed, err := grpcframe.MarshalProto(&vllmpb.GenerateRequest{
		Model:  "llama-3-8b",
		Prompt: &vllmpb.GenerateRequest_TokenIds{TokenIds: &vllmpb.TokenIds{Ids: []uint32{1, 2, 3}}},
		Kv: &vllmpb.KVCacheParameters{
			CacheSalt:                "tenant-a",
			KvTransferParamsEncoding: &vllmpb.KVCacheParameters_KvTransferParams{KvTransferParams: vllmTransfer},
			EcTransferParamsEncoding: &vllmpb.KVCacheParameters_EcTransferParams{EcTransferParams: vllmTransfer},
		},
		KvHints: &vllmpb.KVHintsEnvelope{MessageId: "coordinator", Actions: []*vllmpb.KVHintAction{{ActionType: "kv.fetch"}}},
	})
	require.NoError(t, err)

	sglangFramed, err := grpcframe.MarshalProto(&sglangapiv1.GenerateRequest{
		InputIds: &sglangapiv1.TokenIdsOrList{Value: &sglangapiv1.TokenIdsOrList_One{One: &sglangapiv1.TokenIds{Ids: []int64{1, 2, 3}}}},
		BootstrapHost: &sglangapiv1.OptionalStringOrList{Value: &sglangapiv1.OptionalStringOrList_One{
			One: &sglangapiv1.OptionalString{Value: proto.String("10.0.0.9")},
		}},
		BootstrapPort: &sglangapiv1.OptionalInt64OrList{Value: &sglangapiv1.OptionalInt64OrList_One{
			One: &sglangapiv1.OptionalInt64{Value: proto.Int64(8998)},
		}},
		BootstrapRoom: &sglangapiv1.OptionalInt64OrList{Value: &sglangapiv1.OptionalInt64OrList_One{
			One: &sglangapiv1.OptionalInt64{Value: proto.Int64(7)},
		}},
	})
	require.NoError(t, err)

	cases := []struct {
		name    string
		path    string
		profile string
		parser  fwkrh.Parser
		raw     []byte
		signer  *reqcommon.TrustedCallerAuth
		policy  reqcommon.BodyFieldsSanitizationPolicy
	}{
		{
			name:    "chat_completions_strip_policy",
			path:    reqcommon.PathChatCompletions,
			profile: "decode",
			parser:  openai.NewOpenAIParser(),
			raw:     []byte(`{"model":"llama-3-8b","messages":[{"role":"user","content":"hi"}],"kv_transfer_params":{"prompt_token_ids":[1,2],"do_remote_prefill":true},"ec_transfer_params":{"image":[]}}`),
			signer:  newSigner,
			policy:  reqcommon.BodyFieldsSanitizationPolicyStrip,
		},
		{
			name:    "chat_completions_reject_policy_rotated_key",
			path:    reqcommon.PathChatCompletions,
			profile: "prefill",
			parser:  openai.NewOpenAIParser(),
			raw:     []byte(`{"model":"llama-3-8b","messages":[{"role":"user","content":"hi"}],"prompt_token_ids":[1,2,3],"kv_transfer_params":{"do_remote_decode":true}}`),
			signer:  oldSigner,
			policy:  reqcommon.BodyFieldsSanitizationPolicyReject,
		},
		{
			name:    "vllm_generate_token_route",
			path:    reqcommon.PathVLLMGenerate,
			profile: "prefill",
			parser:  vllmhttp.NewVllmHTTPParser(),
			raw:     []byte(`{"model":"llama-3-8b","token_ids":[1,2,3],"kv_transfer_params":{"do_remote_decode":true}}`),
			signer:  newSigner,
			policy:  reqcommon.BodyFieldsSanitizationPolicyStrip,
		},
		{
			name:    "embeddings_non_render_route",
			path:    "/v1/embeddings",
			profile: "decode",
			parser:  openai.NewOpenAIParser(),
			raw:     []byte(`{"model":"embed-1","input":"hello","kv_transfer_params":{"remote_prefiller":"10.0.0.1:8000"}}`),
			signer:  newSigner,
			policy:  reqcommon.BodyFieldsSanitizationPolicyReject,
		},
		{
			name:    "vertex_ai_grpc_text_route",
			path:    "/google.cloud.aiplatform.v1beta1.PredictionService/ChatCompletions",
			profile: "decode",
			parser:  vertexai.NewVertexAIParser(),
			raw:     vertexFramed,
			signer:  newSigner,
			policy:  reqcommon.BodyFieldsSanitizationPolicyReject,
		},
		{
			name:    "vllm_inference_grpc_route",
			path:    vllmpb.Inference_Generate_FullMethodName,
			profile: "prefill",
			parser:  vllminference.NewVllmInferenceParser(),
			raw:     vllmFramed,
			signer:  newSigner,
			policy:  reqcommon.BodyFieldsSanitizationPolicyStrip,
		},
		{
			name:    "sglang_grpc_route",
			path:    sglangapiv1.SglangService_Generate_FullMethodName,
			profile: "decode",
			parser:  sglanggrpc.NewSGLangGRPCParser(),
			raw:     sglangFramed,
			signer:  oldSigner,
			policy:  reqcommon.BodyFieldsSanitizationPolicyReject,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			metrics.Reset()
			dir, ctx := newSinglePodDirector(t, newSanitizeScheduleResult())
			dir.requestControlPlugins = *NewConfig().
				WithAdmissionPlugins(newMockAdmissionPlugin("admit", nil)).
				WithBodyFieldsSanitizationPolicy(tc.policy).
				WithTrustedCallerAuth(verifier)

			headers := map[string]string{
				":path":                              tc.path,
				reqcommon.EPPProfileHeaderKey:        tc.profile,
				reqcommon.TrustedCallerAuthHeaderKey: tc.signer.Sign(tc.profile, tc.raw),
			}
			parsed, err := tc.parser.ParseRequest(ctx, tc.raw, headers)
			require.NoError(t, err)
			reqCtx := &RequestContext{
				Request: &Request{ID: "req-signed", Headers: headers, RawBody: tc.raw},
				Parser:  tc.parser,
			}

			_, err = dir.HandleRequest(ctx, reqCtx, parsed.Body)
			require.NoError(t, err)
			require.False(t, parsed.Body.Mutated, "signed trusted caller request must not be mutated")
			require.Equal(t, tc.raw, reqCtx.Request.RawBody)
			requireNoSanitizeMetric(t)
			requireTrustedCallerAuthFailureMetric(t, "")
		})
	}
}

func TestDirector_TrustedCallerAuthSanitizesUnauthenticatedRequests(t *testing.T) {
	metrics.Register()

	verifier, err := reqcommon.NewTrustedCallerAuth([][]byte{[]byte(testTrustedCallerKey1)}, 60*time.Second)
	require.NoError(t, err)
	wrongSigner, err := reqcommon.NewTrustedCallerAuth([][]byte{[]byte(testTrustedCallerKey2)}, 60*time.Second)
	require.NoError(t, err)

	raw := []byte(`{"model":"llama-3-8b","messages":[{"role":"user","content":"hi"}],"kv_transfer_params":{"do_remote_prefill":true}}`)
	otherBody := []byte(`{"model":"llama-3-8b","messages":[{"role":"user","content":"yo"}],"kv_transfer_params":{"do_remote_prefill":true}}`)
	require.Equal(t, len(raw), len(otherBody))

	type unauthCase struct {
		name       string
		wantReason string
		headersFor func(body []byte, tampered []byte) map[string]string
	}
	cases := []unauthCase{
		{
			name:       "missing_auth_header",
			wantReason: metrics.TrustedCallerAuthFailureMissing,
			headersFor: func(_ []byte, _ []byte) map[string]string {
				return map[string]string{reqcommon.EPPProfileHeaderKey: "decode"}
			},
		},
		{
			name:       "malformed_auth_header",
			wantReason: metrics.TrustedCallerAuthFailureMalformed,
			headersFor: func(_ []byte, _ []byte) map[string]string {
				return map[string]string{
					reqcommon.EPPProfileHeaderKey:        "decode",
					reqcommon.TrustedCallerAuthHeaderKey: "not-a-valid-sig",
				}
			},
		},
		{
			name:       "wrong_secret",
			wantReason: metrics.TrustedCallerAuthFailureInvalid,
			headersFor: func(body []byte, _ []byte) map[string]string {
				return map[string]string{
					reqcommon.EPPProfileHeaderKey:        "decode",
					reqcommon.TrustedCallerAuthHeaderKey: wrongSigner.Sign("decode", body),
				}
			},
		},
		{
			name:       "expired_timestamp",
			wantReason: metrics.TrustedCallerAuthFailureExpired,
			headersFor: func(body []byte, _ []byte) map[string]string {
				return map[string]string{
					reqcommon.EPPProfileHeaderKey:        "decode",
					reqcommon.TrustedCallerAuthHeaderKey: verifier.SignAt("decode", time.Now().Add(-5*time.Minute), body),
				}
			},
		},
		{
			name:       "tampered_body",
			wantReason: metrics.TrustedCallerAuthFailureInvalid,
			headersFor: func(_ []byte, tampered []byte) map[string]string {
				return map[string]string{
					reqcommon.EPPProfileHeaderKey:        "decode",
					reqcommon.TrustedCallerAuthHeaderKey: verifier.Sign("decode", tampered),
				}
			},
		},
		{
			name:       "tampered_profile",
			wantReason: metrics.TrustedCallerAuthFailureInvalid,
			headersFor: func(body []byte, _ []byte) map[string]string {
				return map[string]string{
					reqcommon.EPPProfileHeaderKey:        "decode",
					reqcommon.TrustedCallerAuthHeaderKey: verifier.Sign("encode", body),
				}
			},
		},
		{
			name:       "unsanitized_body_header_overrides_valid_signature",
			wantReason: "",
			headersFor: func(body []byte, _ []byte) map[string]string {
				return map[string]string{
					reqcommon.EPPProfileHeaderKey:        "decode",
					reqcommon.UnsanitizedBodyHeaderKey:   "true",
					reqcommon.TrustedCallerAuthHeaderKey: verifier.Sign("decode", body),
				}
			},
		},
	}

	for _, tc := range cases {
		extraHeaders := tc.headersFor(raw, otherBody)

		t.Run(tc.name+"_strip", func(t *testing.T) {
			metrics.Reset()
			dir, ctx := newSinglePodDirector(t, newSanitizeScheduleResult())
			dir.requestControlPlugins = *NewConfig().
				WithAdmissionPlugins(newMockAdmissionPlugin("admit", nil)).
				WithBodyFieldsSanitizationPolicy(reqcommon.BodyFieldsSanitizationPolicyStrip).
				WithTrustedCallerAuth(verifier)

			headers := map[string]string{":path": reqcommon.PathChatCompletions}
			for k, v := range extraHeaders {
				headers[k] = v
			}
			parser := openai.NewOpenAIParser()
			parsed, err := parser.ParseRequest(ctx, raw, headers)
			require.NoError(t, err)
			reqCtx := &RequestContext{
				Request: &Request{ID: "req-unauth-strip", Headers: headers, RawBody: raw},
				Parser:  parser,
			}

			_, err = dir.HandleRequest(ctx, reqCtx, parsed.Body)
			require.NoError(t, err)
			require.True(t, parsed.Body.Mutated)
			require.NotContains(t, forwardedBody(t, reqCtx), reqcommon.FieldKVTransferParams)
			requireTrustedCallerAuthFailureMetric(t, tc.wantReason)
		})

		t.Run(tc.name+"_reject", func(t *testing.T) {
			metrics.Reset()
			dir, ctx := newSinglePodDirector(t, newSanitizeScheduleResult())
			dir.requestControlPlugins = *NewConfig().
				WithAdmissionPlugins(newMockAdmissionPlugin("admit", nil)).
				WithBodyFieldsSanitizationPolicy(reqcommon.BodyFieldsSanitizationPolicyReject).
				WithTrustedCallerAuth(verifier)

			headers := map[string]string{":path": reqcommon.PathChatCompletions}
			for k, v := range extraHeaders {
				headers[k] = v
			}
			parser := openai.NewOpenAIParser()
			parsed, err := parser.ParseRequest(ctx, raw, headers)
			require.NoError(t, err)
			reqCtx := &RequestContext{
				Request: &Request{ID: "req-unauth-reject", Headers: headers, RawBody: raw},
				Parser:  parser,
			}

			_, err = dir.HandleRequest(ctx, reqCtx, parsed.Body)
			var reqErr errcommon.Error
			require.ErrorAs(t, err, &reqErr)
			require.Equal(t, errcommon.BadRequest, reqErr.Code)
			requireTrustedCallerAuthFailureMetric(t, tc.wantReason)
		})
	}

	dropTransferRoutes := []struct {
		name      string
		path      string
		parser    fwkrh.Parser
		raw       []byte
		otherBody []byte
		keptField string
	}{
		{
			name:      "vllm_generate",
			path:      reqcommon.PathVLLMGenerate,
			parser:    vllmhttp.NewVllmHTTPParser(),
			raw:       []byte(`{"model":"llama-3-8b","token_ids":[1,2,3],"kv_transfer_params":{"do_remote_decode":true}}`),
			otherBody: []byte(`{"model":"llama-3-8b","token_ids":[4,5,6],"kv_transfer_params":{"do_remote_decode":true}}`),
			keptField: "token_ids",
		},
		{
			name:      "token_array_completions",
			path:      reqcommon.PathCompletions,
			parser:    openai.NewOpenAIParser(),
			raw:       []byte(`{"model":"llama-3-8b","prompt":[1,2,3],"kv_transfer_params":{"do_remote_prefill":true}}`),
			otherBody: []byte(`{"model":"llama-3-8b","prompt":[4,5,6],"kv_transfer_params":{"do_remote_prefill":true}}`),
			keptField: reqcommon.FieldPrompt,
		},
		{
			name:      "sglang_generate",
			path:      reqcommon.PathSGLangGenerate,
			parser:    sglanghttp.NewSGLangHTTPParser(),
			raw:       []byte(`{"input_ids":[1,2,3],"kv_transfer_params":{"do_remote_prefill":true}}`),
			otherBody: []byte(`{"input_ids":[4,5,6],"kv_transfer_params":{"do_remote_prefill":true}}`),
			keptField: reqcommon.FieldInputIDs,
		},
		{
			name:      "embeddings",
			path:      "/v1/embeddings",
			parser:    openai.NewOpenAIParser(),
			raw:       []byte(`{"model":"embed-1","input":"hello","kv_transfer_params":{"remote_prefiller":"10.0.0.1:8000"}}`),
			otherBody: []byte(`{"model":"embed-1","input":"world","kv_transfer_params":{"remote_prefiller":"10.0.0.1:8000"}}`),
			keptField: reqcommon.FieldInput,
		},
	}

	for _, rt := range dropTransferRoutes {
		for _, tc := range cases {
			t.Run("drop_transfer_params/"+rt.name+"/"+tc.name, func(t *testing.T) {
				metrics.Reset()
				dir, ctx := newSinglePodDirector(t, newSanitizeScheduleResult())
				dir.requestControlPlugins = *NewConfig().
					WithAdmissionPlugins(newMockAdmissionPlugin("admit", nil)).
					WithBodyFieldsSanitizationPolicy(reqcommon.BodyFieldsSanitizationPolicyStrip).
					WithTrustedCallerAuth(verifier)

				headers := map[string]string{":path": rt.path}
				for k, v := range tc.headersFor(rt.raw, rt.otherBody) {
					headers[k] = v
				}
				parsed, err := rt.parser.ParseRequest(ctx, rt.raw, headers)
				require.NoError(t, err)
				reqCtx := &RequestContext{
					Request: &Request{ID: "req-unauth-drop-transfer", Headers: headers, RawBody: rt.raw},
					Parser:  rt.parser,
				}

				_, err = dir.HandleRequest(ctx, reqCtx, parsed.Body)
				require.NoError(t, err)
				require.True(t, parsed.Body.Mutated)
				out := forwardedBody(t, reqCtx)
				require.NotContains(t, out, reqcommon.FieldKVTransferParams)
				require.Contains(t, out, rt.keptField)
				requireNoSanitizeMetric(t)
				requireTrustedCallerAuthFailureMetric(t, tc.wantReason)
			})
		}
	}

	vllmTransfer, err := structpb.NewStruct(map[string]any{"do_remote_prefill": true})
	require.NoError(t, err)
	vllmClean := &vllmpb.GenerateRequest{
		Model:  "llama-3-8b",
		Prompt: &vllmpb.GenerateRequest_TokenIds{TokenIds: &vllmpb.TokenIds{Ids: []uint32{1, 2, 3}}},
		Kv:     &vllmpb.KVCacheParameters{CacheSalt: "tenant-a"},
	}
	vllmSpoofed := proto.Clone(vllmClean).(*vllmpb.GenerateRequest)
	vllmSpoofed.Kv.KvTransferParamsEncoding = &vllmpb.KVCacheParameters_KvTransferParams{KvTransferParams: vllmTransfer}
	vllmSpoofed.Kv.EcTransferParamsEncoding = &vllmpb.KVCacheParameters_EcTransferParams{EcTransferParams: vllmTransfer}
	vllmSpoofed.KvHints = &vllmpb.KVHintsEnvelope{MessageId: "client", Actions: []*vllmpb.KVHintAction{{ActionType: "kv.fetch"}}}
	vllmRaw, err := grpcframe.MarshalProto(vllmSpoofed)
	require.NoError(t, err)
	vllmOther := proto.Clone(vllmSpoofed).(*vllmpb.GenerateRequest)
	vllmOther.Kv.CacheSalt = "tenant-b"
	vllmOtherRaw, err := grpcframe.MarshalProto(vllmOther)
	require.NoError(t, err)

	sglangClean := &sglangapiv1.GenerateRequest{
		InputIds: &sglangapiv1.TokenIdsOrList{Value: &sglangapiv1.TokenIdsOrList_One{One: &sglangapiv1.TokenIds{Ids: []int64{1, 2, 3}}}},
	}
	sglangSpoofed := proto.Clone(sglangClean).(*sglangapiv1.GenerateRequest)
	sglangSpoofed.BootstrapHost = &sglangapiv1.OptionalStringOrList{Value: &sglangapiv1.OptionalStringOrList_One{
		One: &sglangapiv1.OptionalString{Value: proto.String("10.0.0.9")},
	}}
	sglangSpoofed.BootstrapPort = &sglangapiv1.OptionalInt64OrList{Value: &sglangapiv1.OptionalInt64OrList_One{
		One: &sglangapiv1.OptionalInt64{Value: proto.Int64(8998)},
	}}
	sglangSpoofed.BootstrapRoom = &sglangapiv1.OptionalInt64OrList{Value: &sglangapiv1.OptionalInt64OrList_One{
		One: &sglangapiv1.OptionalInt64{Value: proto.Int64(7)},
	}}
	sglangRaw, err := grpcframe.MarshalProto(sglangSpoofed)
	require.NoError(t, err)
	sglangOther := proto.Clone(sglangSpoofed).(*sglangapiv1.GenerateRequest)
	sglangOther.BootstrapRoom.GetOne().Value = proto.Int64(8)
	sglangOtherRaw, err := grpcframe.MarshalProto(sglangOther)
	require.NoError(t, err)

	nativeGRPCRoutes := []struct {
		name      string
		path      string
		parser    fwkrh.Parser
		raw       []byte
		otherBody []byte
		want      proto.Message
		newMsg    func() proto.Message
	}{
		{
			name:      "vllm_inference",
			path:      vllmpb.Inference_Generate_FullMethodName,
			parser:    vllminference.NewVllmInferenceParser(),
			raw:       vllmRaw,
			otherBody: vllmOtherRaw,
			want:      vllmClean,
			newMsg:    func() proto.Message { return &vllmpb.GenerateRequest{} },
		},
		{
			name:      "sglang_grpc",
			path:      sglangapiv1.SglangService_Generate_FullMethodName,
			parser:    sglanggrpc.NewSGLangGRPCParser(),
			raw:       sglangRaw,
			otherBody: sglangOtherRaw,
			want:      sglangClean,
			newMsg:    func() proto.Message { return &sglangapiv1.GenerateRequest{} },
		},
	}

	for _, rt := range nativeGRPCRoutes {
		for _, tc := range cases {
			t.Run("native_grpc_"+rt.name+"_"+tc.name, func(t *testing.T) {
				metrics.Reset()
				dir, ctx := newSinglePodDirector(t, newSanitizeScheduleResult())
				dir.requestControlPlugins = *NewConfig().
					WithAdmissionPlugins(newMockAdmissionPlugin("admit", nil)).
					WithBodyFieldsSanitizationPolicy(reqcommon.BodyFieldsSanitizationPolicyStrip).
					WithTrustedCallerAuth(verifier)

				headers := map[string]string{":path": rt.path}
				for k, v := range tc.headersFor(rt.raw, rt.otherBody) {
					headers[k] = v
				}
				parsed, err := rt.parser.ParseRequest(ctx, rt.raw, headers)
				require.NoError(t, err)
				reqCtx := &RequestContext{
					Request: &Request{ID: "req-unauth-native-grpc", Headers: headers, RawBody: rt.raw},
					Parser:  rt.parser,
				}

				_, err = dir.HandleRequest(ctx, reqCtx, parsed.Body)
				require.NoError(t, err)
				require.True(t, parsed.Body.Mutated)
				payload, err := grpcframe.ParsePayload(reqCtx.Request.RawBody)
				require.NoError(t, err)
				got := rt.newMsg()
				require.NoError(t, proto.Unmarshal(payload, got))
				if diff := cmp.Diff(rt.want, got, protocmp.Transform()); diff != "" {
					t.Errorf("forwarded request mismatch (-want +got):\n%s", diff)
				}
				requireNoSanitizeMetric(t)
				requireTrustedCallerAuthFailureMetric(t, tc.wantReason)
			})
		}
	}
}

func TestDirector_CoordinatorSanitizationMisconfigurationWarning(t *testing.T) {
	metrics.Register()

	verifier, err := reqcommon.NewTrustedCallerAuth([][]byte{[]byte(testTrustedCallerKey1)}, 60*time.Second)
	require.NoError(t, err)
	wrongSigner, err := reqcommon.NewTrustedCallerAuth([][]byte{[]byte(testTrustedCallerKey2)}, 60*time.Second)
	require.NoError(t, err)

	kvBody := []byte(`{"model":"llama-3-8b","messages":[{"role":"user","content":"hi"}],"kv_transfer_params":{"do_remote_prefill":true}}`)
	tokenIDsOnlyBody := []byte(`{"model":"llama-3-8b","messages":[{"role":"user","content":"hi"}],"prompt_token_ids":[1,2,3]}`)

	runTwice := func(t *testing.T, auth *reqcommon.TrustedCallerAuth, policy reqcommon.BodyFieldsSanitizationPolicy, headers map[string]string, raw []byte) string {
		t.Helper()
		metrics.Reset()
		dir, ctx := newSinglePodDirector(t, newSanitizeScheduleResult())
		dir.requestControlPlugins = *NewConfig().
			WithAdmissionPlugins(newMockAdmissionPlugin("admit", nil)).
			WithBodyFieldsSanitizationPolicy(policy).
			WithTrustedCallerAuth(auth)

		logBuf := &strings.Builder{}
		ctx = log.IntoContext(ctx, logutil.NewTestLoggerWithWriter(logBuf))
		parser := openai.NewOpenAIParser()

		for range 2 {
			reqHeaders := map[string]string{":path": reqcommon.PathChatCompletions}
			for k, v := range headers {
				reqHeaders[k] = v
			}
			parsed, err := parser.ParseRequest(ctx, raw, reqHeaders)
			require.NoError(t, err)
			reqCtx := &RequestContext{
				Request: &Request{ID: "req-warn", Headers: reqHeaders, RawBody: raw},
				Parser:  parser,
			}
			_, _ = dir.HandleRequest(ctx, reqCtx, parsed.Body)
		}
		return logBuf.String()
	}

	t.Run("warns_once_when_unconfigured_under_strip", func(t *testing.T) {
		logs := runTwice(t, nil, reqcommon.BodyFieldsSanitizationPolicyStrip,
			map[string]string{reqcommon.EPPProfileHeaderKey: "prefill"}, kvBody)
		require.Equal(t, 1, strings.Count(logs, "WARNING: sanitized transfer fields"))
		require.Contains(t, logs, "requestHandler.trustedCallerAuth")
	})

	t.Run("warns_once_when_unconfigured_under_reject", func(t *testing.T) {
		logs := runTwice(t, nil, reqcommon.BodyFieldsSanitizationPolicyReject,
			map[string]string{reqcommon.EPPProfileHeaderKey: "decode"}, kvBody)
		require.Equal(t, 1, strings.Count(logs, "WARNING: sanitized transfer fields"))
	})

	t.Run("warns_once_with_reason_when_auth_fails", func(t *testing.T) {
		logs := runTwice(t, verifier, reqcommon.BodyFieldsSanitizationPolicyStrip,
			map[string]string{
				reqcommon.EPPProfileHeaderKey:        "decode",
				reqcommon.TrustedCallerAuthHeaderKey: wrongSigner.Sign("decode", kvBody),
			}, kvBody)
		require.Equal(t, 1, strings.Count(logs, "WARNING: sanitized transfer fields"))
		require.Contains(t, logs, reqcommon.ErrTrustedCallerAuthInvalid.Error())
	})

	t.Run("direct_client_missing_warning_does_not_suppress_invalid_or_expired_warning", func(t *testing.T) {
		metrics.Reset()
		dir, ctx := newSinglePodDirector(t, newSanitizeScheduleResult())
		dir.requestControlPlugins = *NewConfig().
			WithAdmissionPlugins(newMockAdmissionPlugin("admit", nil)).
			WithBodyFieldsSanitizationPolicy(reqcommon.BodyFieldsSanitizationPolicyStrip).
			WithTrustedCallerAuth(verifier)

		logBuf := &strings.Builder{}
		ctx = log.IntoContext(ctx, logutil.NewTestLoggerWithWriter(logBuf))
		parser := openai.NewOpenAIParser()

		send := func(extraHeaders map[string]string) {
			reqHeaders := map[string]string{":path": reqcommon.PathChatCompletions}
			for k, v := range extraHeaders {
				reqHeaders[k] = v
			}
			parsed, parseErr := parser.ParseRequest(ctx, kvBody, reqHeaders)
			require.NoError(t, parseErr)
			reqCtx := &RequestContext{
				Request: &Request{ID: "req-warn-distinct", Headers: reqHeaders, RawBody: kvBody},
				Parser:  parser,
			}
			_, handleErr := dir.HandleRequest(ctx, reqCtx, parsed.Body)
			require.NoError(t, handleErr)
		}

		// Two direct-client requests missing the auth header warn once for missing.
		for range 2 {
			send(map[string]string{reqcommon.EPPProfileHeaderKey: "decode"})
		}
		// Subsequent wrong-key and expired Coordinator requests still warn once each.
		for range 2 {
			send(map[string]string{
				reqcommon.EPPProfileHeaderKey:        "decode",
				reqcommon.TrustedCallerAuthHeaderKey: wrongSigner.Sign("decode", kvBody),
			})
		}
		for range 2 {
			send(map[string]string{
				reqcommon.EPPProfileHeaderKey:        "decode",
				reqcommon.TrustedCallerAuthHeaderKey: verifier.SignAt("decode", time.Now().Add(-5*time.Minute), kvBody),
			})
		}

		logs := logBuf.String()
		require.Equal(t, 3, strings.Count(logs, "WARNING: sanitized transfer fields"))
		require.Equal(t, 1, strings.Count(logs, `"reason": "`+reqcommon.ErrTrustedCallerAuthMissing.Error()+`"`))
		require.Equal(t, 1, strings.Count(logs, `"reason": "`+reqcommon.ErrTrustedCallerAuthInvalid.Error()+`"`))
		require.Equal(t, 1, strings.Count(logs, `"reason": "`+reqcommon.ErrTrustedCallerAuthExpired.Error()+`"`))
	})

	t.Run("no_warning_for_passthrough_marked_unsanitized", func(t *testing.T) {
		logs := runTwice(t, nil, reqcommon.BodyFieldsSanitizationPolicyStrip,
			map[string]string{
				reqcommon.EPPProfileHeaderKey:      "decode",
				reqcommon.UnsanitizedBodyHeaderKey: "true",
			}, kvBody)
		require.NotContains(t, logs, "WARNING:")
	})

	t.Run("no_warning_without_epp_profile_header", func(t *testing.T) {
		logs := runTwice(t, nil, reqcommon.BodyFieldsSanitizationPolicyStrip, nil, kvBody)
		require.NotContains(t, logs, "WARNING:")
	})

	t.Run("no_warning_for_non_transfer_fields_only", func(t *testing.T) {
		logs := runTwice(t, nil, reqcommon.BodyFieldsSanitizationPolicyStrip,
			map[string]string{reqcommon.EPPProfileHeaderKey: "decode"}, tokenIDsOnlyBody)
		require.NotContains(t, logs, "WARNING:")
	})

	t.Run("logs_auth_error_on_every_reject_after_warning", func(t *testing.T) {
		logs := runTwice(t, verifier, reqcommon.BodyFieldsSanitizationPolicyReject,
			map[string]string{
				reqcommon.EPPProfileHeaderKey:        "decode",
				reqcommon.TrustedCallerAuthHeaderKey: wrongSigner.Sign("decode", kvBody),
			}, kvBody)
		require.Equal(t, 1, strings.Count(logs, "WARNING: sanitized transfer fields"))
		require.Equal(t, 2, strings.Count(logs, "rejected client-supplied fields"))
		require.Equal(t, 2, strings.Count(logs, `"trustedCallerAuthError": "`+reqcommon.ErrTrustedCallerAuthInvalid.Error()+`"`))
	})

	t.Run("logs_auth_error_on_vertex_ai_reject", func(t *testing.T) {
		metrics.Reset()
		dir, ctx := newSinglePodDirector(t, newSanitizeScheduleResult())
		dir.requestControlPlugins = *NewConfig().
			WithAdmissionPlugins(newMockAdmissionPlugin("admit", nil)).
			WithBodyFieldsSanitizationPolicy(reqcommon.BodyFieldsSanitizationPolicyStrip).
			WithTrustedCallerAuth(verifier)

		logBuf := &strings.Builder{}
		ctx = log.IntoContext(ctx, logutil.NewTestLoggerWithWriter(logBuf))

		vertexMsg := &aiplatformpb.ChatCompletionsRequest{
			Endpoint: "projects/p/locations/l/endpoints/e",
			HttpBody: &httpbody.HttpBody{
				ContentType: reqcommon.ContentTypeJSON,
				Data:        kvBody,
			},
		}
		vertexFramed, err := grpcframe.MarshalProto(vertexMsg)
		require.NoError(t, err)

		parser := vertexai.NewVertexAIParser()
		headers := map[string]string{
			":path":                              "/google.cloud.aiplatform.v1beta1.PredictionService/ChatCompletions",
			reqcommon.EPPProfileHeaderKey:        "decode",
			reqcommon.TrustedCallerAuthHeaderKey: wrongSigner.Sign("decode", vertexFramed),
		}
		parsed, err := parser.ParseRequest(ctx, vertexFramed, headers)
		require.NoError(t, err)
		reqCtx := &RequestContext{
			Request: &Request{ID: "req-vertex-reject-log", Headers: headers, RawBody: vertexFramed},
			Parser:  parser,
		}
		_, err = dir.HandleRequest(ctx, reqCtx, parsed.Body)
		var reqErr errcommon.Error
		require.ErrorAs(t, err, &reqErr)
		require.Equal(t, errcommon.BadRequest, reqErr.Code)

		logs := logBuf.String()
		require.Contains(t, logs, "rejected client-supplied fields")
		require.Contains(t, logs, reqcommon.ErrTrustedCallerAuthInvalid.Error())
	})

	t.Run("warns_once_when_unconfigured_on_native_grpc", func(t *testing.T) {
		metrics.Reset()
		dir, ctx := newSinglePodDirector(t, newSanitizeScheduleResult())
		dir.requestControlPlugins = *NewConfig().
			WithAdmissionPlugins(newMockAdmissionPlugin("admit", nil)).
			WithBodyFieldsSanitizationPolicy(reqcommon.BodyFieldsSanitizationPolicyStrip)

		logBuf := &strings.Builder{}
		ctx = log.IntoContext(ctx, logutil.NewTestLoggerWithWriter(logBuf))

		frame, err := grpcframe.MarshalProto(&sglangapiv1.GenerateRequest{
			InputIds: &sglangapiv1.TokenIdsOrList{Value: &sglangapiv1.TokenIdsOrList_One{One: &sglangapiv1.TokenIds{Ids: []int64{1, 2, 3}}}},
			BootstrapHost: &sglangapiv1.OptionalStringOrList{Value: &sglangapiv1.OptionalStringOrList_One{
				One: &sglangapiv1.OptionalString{Value: proto.String("10.0.0.9")},
			}},
		})
		require.NoError(t, err)

		parser := sglanggrpc.NewSGLangGRPCParser()
		for range 2 {
			headers := map[string]string{
				":path":                       sglangapiv1.SglangService_Generate_FullMethodName,
				reqcommon.EPPProfileHeaderKey: "decode",
			}
			parsed, err := parser.ParseRequest(ctx, frame, headers)
			require.NoError(t, err)
			reqCtx := &RequestContext{
				Request: &Request{ID: "req-grpc-warn", Headers: headers, RawBody: frame},
				Parser:  parser,
			}
			_, err = dir.HandleRequest(ctx, reqCtx, parsed.Body)
			require.NoError(t, err)
		}

		logs := logBuf.String()
		require.Equal(t, 1, strings.Count(logs, "WARNING: sanitized transfer fields"))
		require.Contains(t, logs, "requestHandler.trustedCallerAuth")
		require.Contains(t, logs, parser.TypedName().Type)
		require.Equal(t, 3, strings.Count(logs, `"fields": ["bootstrap_host"]`),
			"both the Coordinator warning and the two drop logs should name the dropped fields")
	})

	t.Run("warns_once_and_logs_auth_error_on_native_grpc", func(t *testing.T) {
		metrics.Reset()
		dir, ctx := newSinglePodDirector(t, newSanitizeScheduleResult())
		dir.requestControlPlugins = *NewConfig().
			WithAdmissionPlugins(newMockAdmissionPlugin("admit", nil)).
			WithBodyFieldsSanitizationPolicy(reqcommon.BodyFieldsSanitizationPolicyStrip).
			WithTrustedCallerAuth(verifier)

		logBuf := &strings.Builder{}
		ctx = log.IntoContext(ctx, logutil.NewTestLoggerWithWriter(logBuf))

		transferParams, err := structpb.NewStruct(map[string]any{"do_remote_prefill": true})
		require.NoError(t, err)
		frame, err := grpcframe.MarshalProto(&vllmpb.GenerateRequest{
			Model:  "llama-3-8b",
			Prompt: &vllmpb.GenerateRequest_TokenIds{TokenIds: &vllmpb.TokenIds{Ids: []uint32{1, 2, 3}}},
			Kv:     &vllmpb.KVCacheParameters{KvTransferParamsEncoding: &vllmpb.KVCacheParameters_KvTransferParams{KvTransferParams: transferParams}},
		})
		require.NoError(t, err)

		parser := vllminference.NewVllmInferenceParser()
		for range 2 {
			headers := map[string]string{
				":path":                              vllmpb.Inference_Generate_FullMethodName,
				reqcommon.EPPProfileHeaderKey:        "decode",
				reqcommon.TrustedCallerAuthHeaderKey: wrongSigner.Sign("decode", frame),
			}
			parsed, err := parser.ParseRequest(ctx, frame, headers)
			require.NoError(t, err)
			reqCtx := &RequestContext{
				Request: &Request{ID: "req-grpc-auth-warn", Headers: headers, RawBody: frame},
				Parser:  parser,
			}
			_, err = dir.HandleRequest(ctx, reqCtx, parsed.Body)
			require.NoError(t, err)
		}

		logs := logBuf.String()
		require.Equal(t, 1, strings.Count(logs, "WARNING: sanitized transfer fields"))
		require.Equal(t, 2, strings.Count(logs, "dropped client-supplied transfer fields"))
		require.Equal(t, 3, strings.Count(logs, `"fields": ["kv.kv_transfer_params"]`),
			"both the Coordinator warning and the two drop logs should name the dropped fields")
		require.Equal(t, 2, strings.Count(logs, `"trustedCallerAuthError": "`+reqcommon.ErrTrustedCallerAuthInvalid.Error()+`"`))
	})
}

// nativeGRPCSanitizeCases are the policies under which the EPP removes the
// client's transfer fields from a native gRPC generate request.
var nativeGRPCSanitizeCases = []struct {
	name          string
	policy        reqcommon.BodyFieldsSanitizationPolicy
	trustedCaller bool
	headers       map[string]string
	wantDrop      bool
}{
	{name: "strip_drops", policy: reqcommon.BodyFieldsSanitizationPolicyStrip, wantDrop: true},
	{name: "unset_policy_drops", policy: "", wantDrop: true},
	{name: "reject_drops_without_an_error", policy: reqcommon.BodyFieldsSanitizationPolicyReject, wantDrop: true},
	{name: "trust_caller_keeps", policy: reqcommon.BodyFieldsSanitizationPolicyTrustCaller, wantDrop: false},
	{
		name:     "trust_caller_drops_when_marked_unsanitized",
		policy:   reqcommon.BodyFieldsSanitizationPolicyTrustCaller,
		headers:  map[string]string{reqcommon.UnsanitizedBodyHeaderKey: "true"},
		wantDrop: true,
	},
	{
		name:          "adapter_trusted_caller_keeps",
		policy:        reqcommon.BodyFieldsSanitizationPolicyStrip,
		trustedCaller: true,
		wantDrop:      false,
	},
	{
		name:          "adapter_trusted_caller_drops_when_marked_unsanitized",
		policy:        reqcommon.BodyFieldsSanitizationPolicyStrip,
		trustedCaller: true,
		headers:       map[string]string{reqcommon.UnsanitizedBodyHeaderKey: "true"},
		wantDrop:      true,
	},
}

// handleNativeGRPCRequest runs one framed generate request through the director
// and returns the frame that the EPP forwards.
// SGLang's gRPC server reads the rank only from routed_dp_rank, so the EPP
// writes the rank it picked there and leaves the other transfer fields as the
// sanitization policy left them.
func TestDirector_SGLangGRPCRankEndpointWritesRoutedDPRank(t *testing.T) {
	clean := &sglangapiv1.GenerateRequest{
		Text: &sglangapiv1.StringOrList{Value: &sglangapiv1.StringOrList_One{One: "hello"}},
	}
	withTransfer := proto.Clone(clean).(*sglangapiv1.GenerateRequest)
	withTransfer.BootstrapRoom = &sglangapiv1.OptionalInt64OrList{Value: &sglangapiv1.OptionalInt64OrList_One{
		One: &sglangapiv1.OptionalInt64{Value: proto.Int64(7)},
	}}
	withTransfer.RoutedDpRank = proto.Int64(3)
	withTransfer.DisaggPrefillDpRank = proto.Int64(5)
	frame, err := grpcframe.MarshalProto(withTransfer)
	require.NoError(t, err)
	withRank := func(r *sglangapiv1.GenerateRequest, rank int64) *sglangapiv1.GenerateRequest {
		out := proto.Clone(r).(*sglangapiv1.GenerateRequest)
		out.RoutedDpRank = proto.Int64(rank)
		return out
	}
	withRankAndPriority := withRank(withTransfer, 2)
	withRankAndPriority.Priority = proto.Int64(0)

	tests := []struct {
		name         string
		rankByHeader bool
		policy       reqcommon.BodyFieldsSanitizationPolicy
		// sidecarHeader is a P/D sidecar stage header a PreRequest plugin sets.
		sidecarHeader     string
		propagatePriority bool
		want              *sglangapiv1.GenerateRequest
		wantMutated       bool
	}{
		{name: "rank_endpoint_untrusted_client", rankByHeader: true, policy: reqcommon.BodyFieldsSanitizationPolicyStrip,
			want: withRank(clean, 2), wantMutated: true},
		{name: "rank_endpoint_trusted_caller_keeps_transfer_fields", rankByHeader: true, policy: reqcommon.BodyFieldsSanitizationPolicyTrustCaller,
			want: withRank(withTransfer, 2), wantMutated: true},
		{name: "endpoint_without_ranks_untrusted_client", policy: reqcommon.BodyFieldsSanitizationPolicyStrip,
			want: clean, wantMutated: true},
		{name: "endpoint_without_ranks_trusted_caller", policy: reqcommon.BodyFieldsSanitizationPolicyTrustCaller,
			want: withTransfer, wantMutated: false},
		// The sidecar sets routed_dp_rank on each leg, so the frame is not copied.
		{name: "rank_endpoint_through_sidecar_prefill", rankByHeader: true, policy: reqcommon.BodyFieldsSanitizationPolicyTrustCaller,
			sidecarHeader: routing.PrefillEndpointHeader, want: withTransfer, wantMutated: false},
		{name: "rank_endpoint_through_sidecar_encode_legacy_header", rankByHeader: true, policy: reqcommon.BodyFieldsSanitizationPolicyTrustCaller,
			sidecarHeader: routing.LegacyEncoderEndpointsHeader, want: withTransfer, wantMutated: false},
		{name: "rank_endpoint_with_priority_rewrite", rankByHeader: true, policy: reqcommon.BodyFieldsSanitizationPolicyTrustCaller,
			propagatePriority: true, want: withRankAndPriority, wantMutated: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			result := newSanitizeScheduleResult()
			md := result.ProfileResults["default"].TargetEndpoints[0].GetMetadata()
			md.RankIndex, md.RankByHeader = 2, tt.rankByHeader
			dir, ctx := newSinglePodDirector(t, result)
			cfg := NewConfig().
				WithAdmissionPlugins(newMockAdmissionPlugin("admit", nil)).
				WithBodyFieldsSanitizationPolicy(tt.policy).
				WithPropagatePriority(tt.propagatePriority)
			if tt.sidecarHeader != "" {
				cfg = cfg.WithPreRequestPlugins(&mockPreRequestPlugin{name: "disagg", modifyFn: func(r *fwksched.InferenceRequest) {
					r.Headers[tt.sidecarHeader] = "10.0.0.9:8000"
				}})
			}
			dir.requestControlPlugins = *cfg

			parser := sglanggrpc.NewSGLangGRPCParser()
			headers := map[string]string{":path": sglangapiv1.SglangService_Generate_FullMethodName}
			parsed, err := parser.ParseRequest(ctx, frame, headers)
			require.NoError(t, err)
			reqCtx := &RequestContext{
				Request: &Request{ID: "req-grpc", Headers: headers, RawBody: frame},
				Parser:  parser,
			}
			_, err = dir.HandleRequest(ctx, reqCtx, parsed.Body)
			require.NoError(t, err)

			payload, err := grpcframe.ParsePayload(reqCtx.Request.RawBody)
			require.NoError(t, err)
			var got sglangapiv1.GenerateRequest
			require.NoError(t, proto.Unmarshal(payload, &got))
			if diff := cmp.Diff(tt.want, &got, protocmp.Transform()); diff != "" {
				t.Errorf("forwarded request mismatch (-want +got):\n%s", diff)
			}
			require.Equal(t, tt.wantMutated, parsed.Body.Mutated)
		})
	}
}

func handleNativeGRPCRequest(t *testing.T, policy reqcommon.BodyFieldsSanitizationPolicy, trustedCaller bool, parser fwkrh.Parser, path string, extraHeaders map[string]string, frame []byte) (forwarded []byte, mutated bool) {
	t.Helper()
	dir, ctx := newSinglePodDirector(t, newSanitizeScheduleResult())
	dir.requestControlPlugins = *NewConfig().
		WithAdmissionPlugins(newMockAdmissionPlugin("admit", nil)).
		WithBodyFieldsSanitizationPolicy(policy)

	headers := map[string]string{":path": path}
	for k, v := range extraHeaders {
		headers[k] = v
	}
	parsed, err := parser.ParseRequest(ctx, frame, headers)
	require.NoError(t, err)
	reqCtx := &RequestContext{
		TrustedCaller: trustedCaller,
		Request:       &Request{ID: "req-grpc", Headers: headers, RawBody: frame},
		Parser:        parser,
	}
	_, err = dir.HandleRequest(ctx, reqCtx, parsed.Body)
	require.NoError(t, err)
	return reqCtx.Request.RawBody, parsed.Body.Mutated
}

func TestDirector_VLLMInferenceDropsClientTransferParams(t *testing.T) {
	newStruct := func(m map[string]any) *structpb.Struct {
		s, err := structpb.NewStruct(m)
		require.NoError(t, err)
		return s
	}
	clean := &vllmpb.GenerateRequest{
		Model:  "llama-3-8b",
		Prompt: &vllmpb.GenerateRequest_TokenIds{TokenIds: &vllmpb.TokenIds{Ids: []uint32{1, 2, 3}}},
		Kv:     &vllmpb.KVCacheParameters{CacheSalt: "tenant-a"},
	}
	spoofed := proto.Clone(clean).(*vllmpb.GenerateRequest)
	spoofed.Kv.KvTransferParamsEncoding = &vllmpb.KVCacheParameters_KvTransferParams{KvTransferParams: newStruct(map[string]any{"do_remote_prefill": true})}
	spoofed.Kv.EcTransferParamsEncoding = &vllmpb.KVCacheParameters_EcTransferParams{EcTransferParams: newStruct(map[string]any{"mm_hash": "abc"})}
	frame, err := grpcframe.MarshalProto(spoofed)
	require.NoError(t, err)

	for _, tt := range nativeGRPCSanitizeCases {
		t.Run(tt.name, func(t *testing.T) {
			forwarded, mutated := handleNativeGRPCRequest(t, tt.policy, tt.trustedCaller, vllminference.NewVllmInferenceParser(),
				vllmpb.Inference_Generate_FullMethodName, tt.headers, frame)

			want := spoofed
			if tt.wantDrop {
				want = clean
			}
			payload, err := grpcframe.ParsePayload(forwarded)
			require.NoError(t, err)
			var got vllmpb.GenerateRequest
			require.NoError(t, proto.Unmarshal(payload, &got))
			if diff := cmp.Diff(want, &got, protocmp.Transform()); diff != "" {
				t.Errorf("forwarded request mismatch (-want +got):\n%s", diff)
			}
			require.Equal(t, tt.wantDrop, mutated)
		})
	}
}

func TestDirector_SGLangGenerateDropsClientBootstrapFields(t *testing.T) {
	clean := &sglangapiv1.GenerateRequest{
		InputIds: &sglangapiv1.TokenIdsOrList{Value: &sglangapiv1.TokenIdsOrList_One{One: &sglangapiv1.TokenIds{Ids: []int64{1, 2, 3}}}},
		Stream:   proto.Bool(true),
	}
	spoofed := proto.Clone(clean).(*sglangapiv1.GenerateRequest)
	spoofed.BootstrapHost = &sglangapiv1.OptionalStringOrList{Value: &sglangapiv1.OptionalStringOrList_One{
		One: &sglangapiv1.OptionalString{Value: proto.String("10.0.0.9")},
	}}
	spoofed.BootstrapPort = &sglangapiv1.OptionalInt64OrList{Value: &sglangapiv1.OptionalInt64OrList_One{
		One: &sglangapiv1.OptionalInt64{Value: proto.Int64(8998)},
	}}
	spoofed.BootstrapRoom = &sglangapiv1.OptionalInt64OrList{Value: &sglangapiv1.OptionalInt64OrList_One{
		One: &sglangapiv1.OptionalInt64{Value: proto.Int64(7)},
	}}
	spoofed.RoutedDpRank = proto.Int64(3)
	spoofed.DisaggPrefillDpRank = proto.Int64(5)
	frame, err := grpcframe.MarshalProto(spoofed)
	require.NoError(t, err)

	for _, tt := range nativeGRPCSanitizeCases {
		t.Run(tt.name, func(t *testing.T) {
			forwarded, mutated := handleNativeGRPCRequest(t, tt.policy, tt.trustedCaller, sglanggrpc.NewSGLangGRPCParser(),
				sglangapiv1.SglangService_Generate_FullMethodName, tt.headers, frame)

			want := spoofed
			if tt.wantDrop {
				want = clean
			}
			payload, err := grpcframe.ParsePayload(forwarded)
			require.NoError(t, err)
			var got sglangapiv1.GenerateRequest
			require.NoError(t, proto.Unmarshal(payload, &got))
			if diff := cmp.Diff(want, &got, protocmp.Transform()); diff != "" {
				t.Errorf("forwarded request mismatch (-want +got):\n%s", diff)
			}
			require.Equal(t, tt.wantDrop, mutated)
		})
	}
}

// A request without transfer fields is forwarded as the client sent it.
func TestDirector_CleanNativeGRPCRequestIsNotMutated(t *testing.T) {
	frame, err := grpcframe.MarshalProto(&vllmpb.GenerateRequest{
		Model:  "llama-3-8b",
		Prompt: &vllmpb.GenerateRequest_TokenIds{TokenIds: &vllmpb.TokenIds{Ids: []uint32{1, 2, 3}}},
		Kv:     &vllmpb.KVCacheParameters{CacheSalt: "tenant-a"},
	})
	require.NoError(t, err)

	forwarded, mutated := handleNativeGRPCRequest(t, reqcommon.BodyFieldsSanitizationPolicyStrip, false,
		vllminference.NewVllmInferenceParser(), vllmpb.Inference_Generate_FullMethodName, nil, frame)

	require.False(t, mutated)
	require.Equal(t, frame, forwarded)
}

type failingDropperParser struct {
	fwkrh.Parser
	err error
}

func (p *failingDropperParser) DropTransferFields(fwkrequest.MarshalablePayload) (fwkrequest.MarshalablePayload, []string, error) {
	return nil, nil, p.err
}

func TestDropWireTransferFieldsMapsErrorsToCanonicalError(t *testing.T) {
	baseParser := vllminference.NewVllmInferenceParser()
	body := &fwkrequest.InferenceRequestBody{Payload: fwkrequest.PayloadBytes{0, 0, 0, 0, 0}}
	dir := &Director{}

	t.Run("untyped_error_becomes_internal", func(t *testing.T) {
		reqCtx := &RequestContext{
			Request: &Request{},
			Parser: &failingDropperParser{
				Parser: baseParser,
				err:    errors.New("malformed frame"),
			},
		}
		err := dir.dropWireTransferFields(t.Context(), reqCtx, body)
		require.Equal(t, errcommon.Internal, errcommon.CanonicalCode(err))
	})

	t.Run("typed_error_is_preserved", func(t *testing.T) {
		want := errcommon.Error{Code: errcommon.BadRequest, Msg: "bad payload"}
		reqCtx := &RequestContext{
			Request: &Request{},
			Parser: &failingDropperParser{
				Parser: baseParser,
				err:    want,
			},
		}
		err := dir.dropWireTransferFields(t.Context(), reqCtx, body)
		require.Equal(t, want, err)
	})
}

func TestDirector_RoutingHeaderAuthFailureMetricsAndWarning(t *testing.T) {
	metrics.Register()

	const (
		customHeader   = "x-rollout-revision"
		revision       = "ready-revision"
		profile        = "decode"
		warningMessage = "WARNING: dropped protected routing headers"
	)
	verifier, err := reqcommon.NewTrustedCallerAuth([][]byte{[]byte(testTrustedCallerKey1)}, 60*time.Second)
	require.NoError(t, err)
	wrongSigner, err := reqcommon.NewTrustedCallerAuth([][]byte{[]byte(testTrustedCallerKey2)}, 60*time.Second)
	require.NoError(t, err)

	routingFor := func(value string) string {
		return url.Values{
			reqcommon.DisaggregatedRevisionHeaderKey: {value},
			customHeader:                             {value},
		}.Encode()
	}

	// sendWithTrust runs each header set through one Director and returns the logs and
	// the headers the screeners observed on the last request.
	sendWithTrust := func(t *testing.T, auth *reqcommon.TrustedCallerAuth, trustedCaller bool, requests ...map[string]string) (string, []*revisionScreener) {
		t.Helper()
		metrics.Reset()
		defaultScreener := &revisionScreener{
			mockScreener: mockScreener{name: "default-revision"},
			header:       reqcommon.DisaggregatedRevisionHeaderKey,
		}
		customScreener := &revisionScreener{
			mockScreener: mockScreener{name: "custom-revision"},
			header:       customHeader,
		}
		admitter := newMockAdmissionPlugin("routing-auth-admit", nil)
		datalayer.RegisterScopeSpecs([]fwkplugin.Plugin{admitter, defaultScreener, customScreener})
		dir, ctx := newSinglePodDirector(t, singlePodSchedulingResult())
		dir.requestControlPlugins = *NewConfig().
			WithAdmissionPlugins(admitter).
			WithBodyFieldsSanitizationPolicy(reqcommon.BodyFieldsSanitizationPolicyStrip).
			WithScreeners(defaultScreener, customScreener).
			WithTrustedCallerAuth(auth)
		logBuf := &strings.Builder{}
		ctx = log.IntoContext(ctx, logutil.NewTestLoggerWithWriter(logBuf))
		for _, extra := range requests {
			reqCtx, request := requestHandlingTestRequest(t, "routing-auth")
			reqCtx.TrustedCaller = trustedCaller
			request.Headers[reqcommon.DisaggregatedRevisionHeaderKey] = revision
			request.Headers[customHeader] = revision
			for k, v := range extra {
				request.Headers[k] = v
			}
			parsed, parseErr := reqCtx.Parser.ParseRequest(ctx, request.RawBody, request.Headers)
			require.NoError(t, parseErr)
			_, handleErr := dir.HandleRequest(ctx, reqCtx, parsed.Body)
			require.NoError(t, handleErr)
		}
		return logBuf.String(), []*revisionScreener{defaultScreener, customScreener}
	}
	send := func(t *testing.T, auth *reqcommon.TrustedCallerAuth, requests ...map[string]string) (string, []*revisionScreener) {
		t.Helper()
		return sendWithTrust(t, auth, false, requests...)
	}
	requireDropped := func(t *testing.T, screeners []*revisionScreener) {
		t.Helper()
		for _, screener := range screeners {
			require.NotNil(t, screener.seenHeaders, "%s screener did not run", screener.header)
			require.NotContains(t, screener.seenHeaders, screener.header)
		}
	}
	// The default request body; proofs must cover the exact wire bytes.
	_, sample := requestHandlingTestRequest(t, "routing-auth")
	body := sample.RawBody

	dropTests := []struct {
		name       string
		proof      string
		wantReason string
	}{
		{
			name:       "different_revision",
			proof:      verifier.SignRoutingHeaders(profile, routingFor("other-revision"), body),
			wantReason: metrics.TrustedCallerAuthFailureInvalid,
		},
		{
			name:       "malformed_proof",
			proof:      routingFor(revision) + ";not-a-signature",
			wantReason: metrics.TrustedCallerAuthFailureMalformed,
		},
		{
			name:       "expired_proof",
			proof:      routingFor(revision) + ";" + verifier.SignAt(profile, time.Now().Add(-5*time.Minute), body),
			wantReason: metrics.TrustedCallerAuthFailureExpired,
		},
		{
			name:       "wrong_key_proof",
			proof:      wrongSigner.SignRoutingHeaders(profile, routingFor(revision), body),
			wantReason: metrics.TrustedCallerAuthFailureInvalid,
		},
	}
	for _, tc := range dropTests {
		t.Run(tc.name, func(t *testing.T) {
			logs, screeners := send(t, verifier, map[string]string{
				reqcommon.EPPProfileHeaderKey:         profile,
				reqcommon.TrustedRoutingAuthHeaderKey: tc.proof,
			})
			requireDropped(t, screeners)
			requireTrustedCallerAuthFailureMetricForCheck(t, metrics.TrustedCallerAuthCheckRoutingHeaders, tc.wantReason)
			require.NotContains(t, logs, warningMessage)
		})
	}

	t.Run("missing_proof_warns_once_with_epp_profile", func(t *testing.T) {
		extra := map[string]string{reqcommon.EPPProfileHeaderKey: profile}
		logs, screeners := send(t, verifier, extra, extra)
		requireDropped(t, screeners)
		require.Equal(t, 1, strings.Count(logs, warningMessage))
		require.Contains(t, logs, reqcommon.DisaggregatedRevisionHeaderKey)
		require.Contains(t, logs, customHeader)
		require.NotContains(t, logs, revision, "header values must not be logged")
		requireTrustedCallerAuthFailureMetricCount(t, metrics.TrustedCallerAuthCheckRoutingHeaders, metrics.TrustedCallerAuthFailureMissing, 2)
	})

	t.Run("missing_proof_no_warning_without_epp_profile", func(t *testing.T) {
		logs, screeners := send(t, verifier, nil)
		requireDropped(t, screeners)
		require.NotContains(t, logs, warningMessage)
		requireTrustedCallerAuthFailureMetricForCheck(t, metrics.TrustedCallerAuthCheckRoutingHeaders, metrics.TrustedCallerAuthFailureMissing)
	})

	t.Run("no_warning_when_unsanitized_or_unconfigured", func(t *testing.T) {
		logs, screeners := send(t, verifier, map[string]string{
			reqcommon.EPPProfileHeaderKey:      profile,
			reqcommon.UnsanitizedBodyHeaderKey: "true",
		})
		requireDropped(t, screeners)
		require.NotContains(t, logs, warningMessage)
		requireTrustedCallerAuthFailureMetric(t, "")

		logs, screeners = send(t, nil, map[string]string{reqcommon.EPPProfileHeaderKey: profile})
		requireDropped(t, screeners)
		require.NotContains(t, logs, warningMessage)
		requireTrustedCallerAuthFailureMetric(t, "")
	})

	t.Run("valid_proof_no_failure_metric_or_warning", func(t *testing.T) {
		logs, screeners := send(t, verifier, map[string]string{
			reqcommon.EPPProfileHeaderKey:         profile,
			reqcommon.TrustedRoutingAuthHeaderKey: verifier.SignRoutingHeaders(profile, routingFor(revision), body),
		})
		for _, screener := range screeners {
			require.Equal(t, revision, screener.seenHeaders[screener.header])
		}
		require.NotContains(t, logs, warningMessage)
		requireTrustedCallerAuthFailureMetric(t, "")
	})

	t.Run("adapter_trusted_caller_no_failure_metric_or_warning", func(t *testing.T) {
		logs, screeners := sendWithTrust(t, verifier, true, map[string]string{
			reqcommon.EPPProfileHeaderKey: profile,
		})
		for _, screener := range screeners {
			require.Equal(t, revision, screener.seenHeaders[screener.header])
		}
		require.NotContains(t, logs, warningMessage)
		requireTrustedCallerAuthFailureMetric(t, "")
	})

	t.Run("adapter_trusted_caller_unsanitized_drops_without_failure_metric_or_warning", func(t *testing.T) {
		logs, screeners := sendWithTrust(t, verifier, true, map[string]string{
			reqcommon.EPPProfileHeaderKey:      profile,
			reqcommon.UnsanitizedBodyHeaderKey: "true",
		})
		requireDropped(t, screeners)
		require.NotContains(t, logs, warningMessage)
		requireTrustedCallerAuthFailureMetric(t, "")
	})
}

func TestDirector_RequestContextTrustedCallerPreservesBodyFields(t *testing.T) {
	metrics.Register()

	verifier, err := reqcommon.NewTrustedCallerAuth([][]byte{[]byte(testTrustedCallerKey1)}, 60*time.Second)
	require.NoError(t, err)

	vertexFramed, err := grpcframe.MarshalProto(&aiplatformpb.ChatCompletionsRequest{
		Endpoint: "projects/p/locations/l/endpoints/e",
		HttpBody: &httpbody.HttpBody{
			ContentType: reqcommon.ContentTypeJSON,
			Data:        []byte(`{"model":"llama-3-8b","messages":[{"role":"user","content":"hi"}],"kv_transfer_params":{"do_remote_prefill":true}}`),
		},
	})
	require.NoError(t, err)

	vllmTransfer, err := structpb.NewStruct(map[string]any{"do_remote_prefill": true})
	require.NoError(t, err)
	vllmFramed, err := grpcframe.MarshalProto(&vllmpb.GenerateRequest{
		Model:  "llama-3-8b",
		Prompt: &vllmpb.GenerateRequest_TokenIds{TokenIds: &vllmpb.TokenIds{Ids: []uint32{1, 2, 3}}},
		Kv: &vllmpb.KVCacheParameters{
			CacheSalt:                "tenant-a",
			KvTransferParamsEncoding: &vllmpb.KVCacheParameters_KvTransferParams{KvTransferParams: vllmTransfer},
		},
	})
	require.NoError(t, err)

	sglangFramed, err := grpcframe.MarshalProto(&sglangapiv1.GenerateRequest{
		InputIds: &sglangapiv1.TokenIdsOrList{Value: &sglangapiv1.TokenIdsOrList_One{One: &sglangapiv1.TokenIds{Ids: []int64{1, 2, 3}}}},
		BootstrapHost: &sglangapiv1.OptionalStringOrList{Value: &sglangapiv1.OptionalStringOrList_One{
			One: &sglangapiv1.OptionalString{Value: proto.String("10.0.0.9")},
		}},
	})
	require.NoError(t, err)

	cases := []struct {
		name         string
		path         string
		parser       fwkrh.Parser
		raw          []byte
		policy       reqcommon.BodyFieldsSanitizationPolicy
		auth         *reqcommon.TrustedCallerAuth
		extraHeaders map[string]string
	}{
		{
			name:   "chat_completions_strip_no_verifier",
			path:   reqcommon.PathChatCompletions,
			parser: openai.NewOpenAIParser(),
			raw:    []byte(`{"model":"llama-3-8b","messages":[{"role":"user","content":"hi"}],"prompt_token_ids":[1,2,3],"kv_transfer_params":{"do_remote_prefill":true},"ec_transfer_params":{"image":[]}}`),
			policy: reqcommon.BodyFieldsSanitizationPolicyStrip,
		},
		{
			name:         "chat_completions_reject_with_verifier_and_no_hmac",
			path:         reqcommon.PathChatCompletions,
			parser:       openai.NewOpenAIParser(),
			raw:          []byte(`{"model":"llama-3-8b","messages":[{"role":"user","content":"hi"}],"prompt_token_ids":[1,2,3],"kv_transfer_params":{"do_remote_prefill":true}}`),
			policy:       reqcommon.BodyFieldsSanitizationPolicyReject,
			auth:         verifier,
			extraHeaders: map[string]string{reqcommon.EPPProfileHeaderKey: "decode"},
		},
		{
			name:         "unsanitized_header_false_keeps_fields",
			path:         reqcommon.PathChatCompletions,
			parser:       openai.NewOpenAIParser(),
			raw:          []byte(`{"model":"llama-3-8b","messages":[{"role":"user","content":"hi"}],"kv_transfer_params":{"do_remote_prefill":true}}`),
			policy:       reqcommon.BodyFieldsSanitizationPolicyReject,
			extraHeaders: map[string]string{reqcommon.UnsanitizedBodyHeaderKey: "false"},
		},
		{
			name:   "vllm_generate_token_route",
			path:   reqcommon.PathVLLMGenerate,
			parser: vllmhttp.NewVllmHTTPParser(),
			raw:    []byte(`{"model":"llama-3-8b","token_ids":[1,2,3],"kv_transfer_params":{"do_remote_decode":true}}`),
			policy: reqcommon.BodyFieldsSanitizationPolicyStrip,
		},
		{
			name:   "embeddings_non_render_route",
			path:   "/v1/embeddings",
			parser: openai.NewOpenAIParser(),
			raw:    []byte(`{"model":"embed-1","input":"hello","kv_transfer_params":{"remote_prefiller":"10.0.0.1:8000"}}`),
			policy: reqcommon.BodyFieldsSanitizationPolicyReject,
		},
		{
			name:   "vertex_ai_grpc_text_route",
			path:   "/google.cloud.aiplatform.v1beta1.PredictionService/ChatCompletions",
			parser: vertexai.NewVertexAIParser(),
			raw:    vertexFramed,
			policy: reqcommon.BodyFieldsSanitizationPolicyReject,
			auth:   verifier,
		},
		{
			name:   "vllm_inference_grpc_route",
			path:   vllmpb.Inference_Generate_FullMethodName,
			parser: vllminference.NewVllmInferenceParser(),
			raw:    vllmFramed,
			policy: reqcommon.BodyFieldsSanitizationPolicyStrip,
			auth:   verifier,
		},
		{
			name:   "sglang_grpc_route",
			path:   sglangapiv1.SglangService_Generate_FullMethodName,
			parser: sglanggrpc.NewSGLangGRPCParser(),
			raw:    sglangFramed,
			policy: reqcommon.BodyFieldsSanitizationPolicyReject,
			auth:   verifier,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			metrics.Reset()
			dir, ctx := newSinglePodDirector(t, newSanitizeScheduleResult())
			dir.requestControlPlugins = *NewConfig().
				WithAdmissionPlugins(newMockAdmissionPlugin("admit", nil)).
				WithBodyFieldsSanitizationPolicy(tc.policy).
				WithTrustedCallerAuth(tc.auth)

			logBuf := &strings.Builder{}
			ctx = log.IntoContext(ctx, logutil.NewTestLoggerWithWriter(logBuf))

			headers := map[string]string{":path": tc.path}
			for k, v := range tc.extraHeaders {
				headers[k] = v
			}
			parsed, err := tc.parser.ParseRequest(ctx, tc.raw, headers)
			require.NoError(t, err)
			reqCtx := &RequestContext{
				TrustedCaller: true,
				Request:       &Request{ID: "req-adapter-trusted", Headers: headers, RawBody: tc.raw},
				Parser:        tc.parser,
			}

			_, err = dir.HandleRequest(ctx, reqCtx, parsed.Body)
			require.NoError(t, err)
			require.False(t, parsed.Body.Mutated, "adapter-trusted request must not be mutated")
			require.Equal(t, tc.raw, reqCtx.Request.RawBody)
			requireNoSanitizeMetric(t)
			requireTrustedCallerAuthFailureMetric(t, "")
			require.NotContains(t, logBuf.String(), "WARNING:")
		})
	}
}

func TestDirector_RequestContextTrustedCallerUnsanitizedStrips(t *testing.T) {
	metrics.Register()

	verifier, err := reqcommon.NewTrustedCallerAuth([][]byte{[]byte(testTrustedCallerKey1)}, 60*time.Second)
	require.NoError(t, err)

	cases := []struct {
		name             string
		path             string
		parser           fwkrh.Parser
		raw              []byte
		unsanitizedValue string
		auth             *reqcommon.TrustedCallerAuth
		wantStripped     []string
		wantKept         string
		wantMetricRoute  string
	}{
		{
			name:             "chat_completions_strip",
			path:             reqcommon.PathChatCompletions,
			parser:           openai.NewOpenAIParser(),
			raw:              []byte(`{"model":"llama-3-8b","messages":[{"role":"user","content":"hi"}],"prompt_token_ids":[1,2,3],"kv_transfer_params":{"do_remote_prefill":true}}`),
			unsanitizedValue: "true",
			auth:             verifier,
			wantStripped:     []string{reqcommon.FieldPromptTokenIDs, reqcommon.FieldKVTransferParams},
			wantKept:         "messages",
			wantMetricRoute:  reqcommon.APITypeChatCompletions.String(),
		},
		{
			name:             "chat_completions_case_and_whitespace_unsanitized",
			path:             reqcommon.PathChatCompletions,
			parser:           openai.NewOpenAIParser(),
			raw:              []byte(`{"model":"llama-3-8b","messages":[{"role":"user","content":"hi"}],"kv_transfer_params":{"do_remote_prefill":true}}`),
			unsanitizedValue: " TRUE ",
			wantStripped:     []string{reqcommon.FieldKVTransferParams},
			wantKept:         "messages",
			wantMetricRoute:  reqcommon.APITypeChatCompletions.String(),
		},
		{
			name:             "sglang_generate_drops_transfer_params",
			path:             reqcommon.PathSGLangGenerate,
			parser:           sglanghttp.NewSGLangHTTPParser(),
			raw:              []byte(`{"input_ids":[1,2,3],"kv_transfer_params":{"do_remote_prefill":true}}`),
			unsanitizedValue: "true",
			wantStripped:     []string{reqcommon.FieldKVTransferParams},
			wantKept:         reqcommon.FieldInputIDs,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			metrics.Reset()
			dir, ctx := newSinglePodDirector(t, newSanitizeScheduleResult())
			dir.requestControlPlugins = *NewConfig().
				WithAdmissionPlugins(newMockAdmissionPlugin("admit", nil)).
				WithBodyFieldsSanitizationPolicy(reqcommon.BodyFieldsSanitizationPolicyStrip).
				WithTrustedCallerAuth(tc.auth)

			logBuf := &strings.Builder{}
			ctx = log.IntoContext(ctx, logutil.NewTestLoggerWithWriter(logBuf))

			headers := map[string]string{
				":path":                            tc.path,
				reqcommon.EPPProfileHeaderKey:      "decode",
				reqcommon.UnsanitizedBodyHeaderKey: tc.unsanitizedValue,
			}
			parsed, err := tc.parser.ParseRequest(ctx, tc.raw, headers)
			require.NoError(t, err)
			reqCtx := &RequestContext{
				TrustedCaller: true,
				Request:       &Request{ID: "req-trusted-unsanitized-strip", Headers: headers, RawBody: tc.raw},
				Parser:        tc.parser,
			}

			_, err = dir.HandleRequest(ctx, reqCtx, parsed.Body)
			require.NoError(t, err)
			require.True(t, parsed.Body.Mutated)
			out := forwardedBody(t, reqCtx)
			for _, field := range tc.wantStripped {
				require.NotContains(t, out, field)
			}
			require.Contains(t, out, tc.wantKept)
			if tc.wantMetricRoute != "" {
				wantMetric := `
# HELP llm_d_epp_body_fields_sanitized_total [ALPHA] Total number of external text-route requests where client-supplied prompt token, fingerprint, KV transfer, or EC transfer fields were stripped or rejected.
# TYPE llm_d_epp_body_fields_sanitized_total counter
llm_d_epp_body_fields_sanitized_total{action="stripped",component="epp",route="` + tc.wantMetricRoute + `"} 1
`
				require.NoError(t, promtestutil.GatherAndCompare(ctrlmetrics.Registry, strings.NewReader(wantMetric), eppBodyFieldsSanitizedMetric))
			} else {
				requireNoSanitizeMetric(t)
			}
			requireTrustedCallerAuthFailureMetric(t, "")
			require.NotContains(t, logBuf.String(), "WARNING:")
		})
	}
}

func TestDirector_RequestContextTrustedCallerUnsanitizedRejects(t *testing.T) {
	metrics.Register()

	verifier, err := reqcommon.NewTrustedCallerAuth([][]byte{[]byte(testTrustedCallerKey1)}, 60*time.Second)
	require.NoError(t, err)

	vertexFramed, err := grpcframe.MarshalProto(&aiplatformpb.ChatCompletionsRequest{
		Endpoint: "projects/p/locations/l/endpoints/e",
		HttpBody: &httpbody.HttpBody{
			ContentType: reqcommon.ContentTypeJSON,
			Data:        []byte(`{"model":"llama-3-8b","messages":[{"role":"user","content":"hi"}],"prompt_token_ids":[1,2,3]}`),
		},
	})
	require.NoError(t, err)

	cases := []struct {
		name      string
		path      string
		parser    fwkrh.Parser
		raw       []byte
		policy    reqcommon.BodyFieldsSanitizationPolicy
		wantField string
	}{
		{
			name:      "chat_completions_reject",
			path:      reqcommon.PathChatCompletions,
			parser:    openai.NewOpenAIParser(),
			raw:       []byte(`{"model":"llama-3-8b","messages":[{"role":"user","content":"hi"}],"kv_transfer_params":{"do_remote_prefill":true}}`),
			policy:    reqcommon.BodyFieldsSanitizationPolicyReject,
			wantField: reqcommon.FieldKVTransferParams,
		},
		{
			name:      "vertex_ai_grpc_reject",
			path:      "/google.cloud.aiplatform.v1beta1.PredictionService/ChatCompletions",
			parser:    vertexai.NewVertexAIParser(),
			raw:       vertexFramed,
			policy:    reqcommon.BodyFieldsSanitizationPolicyStrip,
			wantField: reqcommon.FieldPromptTokenIDs,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			metrics.Reset()
			dir, ctx := newSinglePodDirector(t, newSanitizeScheduleResult())
			dir.requestControlPlugins = *NewConfig().
				WithAdmissionPlugins(newMockAdmissionPlugin("admit", nil)).
				WithBodyFieldsSanitizationPolicy(tc.policy).
				WithTrustedCallerAuth(verifier)

			logBuf := &strings.Builder{}
			ctx = log.IntoContext(ctx, logutil.NewTestLoggerWithWriter(logBuf))

			headers := map[string]string{
				":path":                            tc.path,
				reqcommon.EPPProfileHeaderKey:      "decode",
				reqcommon.UnsanitizedBodyHeaderKey: "true",
			}
			parsed, err := tc.parser.ParseRequest(ctx, tc.raw, headers)
			require.NoError(t, err)
			reqCtx := &RequestContext{
				TrustedCaller: true,
				Request:       &Request{ID: "req-trusted-unsanitized-reject", Headers: headers, RawBody: tc.raw},
				Parser:        tc.parser,
			}

			_, err = dir.HandleRequest(ctx, reqCtx, parsed.Body)
			var reqErr errcommon.Error
			require.ErrorAs(t, err, &reqErr)
			require.Equal(t, errcommon.BadRequest, reqErr.Code)
			require.Contains(t, reqErr.Msg, tc.wantField)
			wantMetric := `
# HELP llm_d_epp_body_fields_sanitized_total [ALPHA] Total number of external text-route requests where client-supplied prompt token, fingerprint, KV transfer, or EC transfer fields were stripped or rejected.
# TYPE llm_d_epp_body_fields_sanitized_total counter
llm_d_epp_body_fields_sanitized_total{action="rejected",component="epp",route="` + reqcommon.APITypeChatCompletions.String() + `"} 1
`
			require.NoError(t, promtestutil.GatherAndCompare(ctrlmetrics.Registry, strings.NewReader(wantMetric), eppBodyFieldsSanitizedMetric))
			requireTrustedCallerAuthFailureMetric(t, "")
			require.NotContains(t, logBuf.String(), "WARNING:")
		})
	}
}

func TestDirector_SanitizesShadowHeaderTrigger(t *testing.T) {
	metrics.Register()

	const (
		triggerHeader = "x-epp-shadow-profile"
		shadowName    = "candidate-v2"
		profile       = "default"
	)
	verifier, err := reqcommon.NewTrustedCallerAuth([][]byte{[]byte(testTrustedCallerKey1)}, 60*time.Second)
	require.NoError(t, err)

	_, sample := requestHandlingTestRequest(t, "shadow-trigger")
	body := sample.RawBody

	validProof := verifier.SignRoutingHeaders(profile, url.Values{triggerHeader: {shadowName}}.Encode(), body)
	wrongValueProof := verifier.SignRoutingHeaders(profile, url.Values{triggerHeader: {"other-shadow"}}.Encode(), body)

	tests := []struct {
		name           string
		policy         reqcommon.BodyFieldsSanitizationPolicy
		auth           *reqcommon.TrustedCallerAuth
		extraHeaders   map[string]string
		wantPreserved  bool
		wantFailReason string
	}{
		{
			name:          "untrusted_caller_default_strip_policy_drops_header",
			policy:        reqcommon.BodyFieldsSanitizationPolicyStrip,
			wantPreserved: false,
		},
		{
			name:          "trust_caller_policy_preserves_header",
			policy:        reqcommon.BodyFieldsSanitizationPolicyTrustCaller,
			wantPreserved: true,
		},
		{
			name:   "trust_caller_with_unsanitized_header_drops_header",
			policy: reqcommon.BodyFieldsSanitizationPolicyTrustCaller,
			extraHeaders: map[string]string{
				reqcommon.UnsanitizedBodyHeaderKey: "true",
			},
			wantPreserved: false,
		},
		{
			name:   "trusted_caller_auth_valid_proof_preserves_header",
			policy: reqcommon.BodyFieldsSanitizationPolicyStrip,
			auth:   verifier,
			extraHeaders: map[string]string{
				reqcommon.EPPProfileHeaderKey:         profile,
				reqcommon.TrustedRoutingAuthHeaderKey: validProof,
			},
			wantPreserved: true,
		},
		{
			name:   "trusted_caller_auth_missing_proof_drops_header",
			policy: reqcommon.BodyFieldsSanitizationPolicyStrip,
			auth:   verifier,
			extraHeaders: map[string]string{
				reqcommon.EPPProfileHeaderKey: profile,
			},
			wantPreserved:  false,
			wantFailReason: metrics.TrustedCallerAuthFailureMissing,
		},
		{
			name:   "trusted_caller_auth_wrong_value_proof_drops_header",
			policy: reqcommon.BodyFieldsSanitizationPolicyStrip,
			auth:   verifier,
			extraHeaders: map[string]string{
				reqcommon.EPPProfileHeaderKey:         profile,
				reqcommon.TrustedRoutingAuthHeaderKey: wrongValueProof,
			},
			wantPreserved:  false,
			wantFailReason: metrics.TrustedCallerAuthFailureInvalid,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			metrics.Reset()
			admitter := newMockAdmissionPlugin("shadow-trigger-admit", nil)
			datalayer.RegisterScopeSpecs([]fwkplugin.Plugin{admitter})
			dir, ctx := newSinglePodDirector(t, singlePodSchedulingResult())
			dir.requestControlPlugins = *NewConfig().
				WithAdmissionPlugins(admitter).
				WithBodyFieldsSanitizationPolicy(tc.policy).
				WithTrustedCallerAuth(tc.auth).
				WithProtectedRoutingHeaders("X-EPP-Shadow-Profile")

			reqCtx, request := requestHandlingTestRequest(t, "shadow-trigger")
			request.Headers[triggerHeader] = shadowName
			for k, v := range tc.extraHeaders {
				request.Headers[k] = v
			}
			parsed, parseErr := reqCtx.Parser.ParseRequest(ctx, request.RawBody, request.Headers)
			require.NoError(t, parseErr)
			_, handleErr := dir.HandleRequest(ctx, reqCtx, parsed.Body)
			require.NoError(t, handleErr)

			if tc.wantPreserved {
				require.Equal(t, shadowName, reqCtx.Request.Headers[triggerHeader])
			} else {
				require.NotContains(t, reqCtx.Request.Headers, triggerHeader)
			}
			if tc.wantFailReason != "" {
				requireTrustedCallerAuthFailureMetricForCheck(t, metrics.TrustedCallerAuthCheckRoutingHeaders, tc.wantFailReason)
			} else {
				requireTrustedCallerAuthFailureMetric(t, "")
			}
		})
	}
}
