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
	"cmp"
	"context"
	"encoding/json"
	"maps"
	"net/http"
	"net/url"
	"runtime"
	"strings"
	"testing"
	"weak"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"

	"github.com/llm-d/llm-d-router/apix/v1alpha2"
	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/gen/vllmpb"
	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/datastore"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/tokenizer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/openai"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/vllmhttp"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/vllminference"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/screener/disaggregatedsetrollout"
)

type mockScreener struct {
	name   string
	screen func([]fwksched.Endpoint) []fwksched.Endpoint
	// consumes declares the endpoint attributes screen reads, so the scope the
	// director applies at Screener lets them through.
	consumes map[fwkplugin.DataKey]any
}

func (f *mockScreener) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "mock-screener", Name: f.name}
}

func (f *mockScreener) Consumes() fwkplugin.DataDependencies {
	return fwkplugin.DataDependencies{Required: f.consumes}
}

func (f *mockScreener) Screen(
	_ context.Context,
	_ *fwksched.InferenceRequest,
	endpoints []fwksched.Endpoint,
) []fwksched.Endpoint {
	return f.screen(endpoints)
}

type revisionScreener struct {
	mockScreener
	header      string
	seenHeaders map[string]string
}

func (s *revisionScreener) TrustedRoutingHeaderName() string { return s.header }

func (s *revisionScreener) Screen(_ context.Context, request *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) []fwksched.Endpoint {
	s.seenHeaders = maps.Clone(request.Headers)
	return endpoints
}

func TestDirectorHandleRequestRoutingTrustAtScreener(t *testing.T) {
	const customHeader = "x-rollout-revision"
	const revision = "ready-revision"
	const profile = "decode"
	auth, err := reqcommon.NewTrustedCallerAuth([][]byte{make([]byte, 32)}, 0)
	require.NoError(t, err)
	tests := []struct {
		name           string
		policy         reqcommon.BodyFieldsSanitizationPolicy
		noVerifier     bool
		trustedCaller  bool
		signedRevision string
		bodyAuth       bool
		unsanitized    bool
		want           string
	}{
		{name: "external", noVerifier: true},
		{name: "body_auth_only", bodyAuth: true},
		{name: "different_revision", signedRevision: "other-revision"},
		{name: "signed_coordinator", signedRevision: revision, want: revision},
		{name: "isolated_coordinator", noVerifier: true, policy: reqcommon.BodyFieldsSanitizationPolicyTrustCaller, want: revision},
		{name: "passthrough", policy: reqcommon.BodyFieldsSanitizationPolicyTrustCaller, signedRevision: revision, unsanitized: true},
		{name: "adapter_trusted_caller", noVerifier: true, trustedCaller: true, want: revision},
		{name: "adapter_trusted_caller_with_verifier", trustedCaller: true, want: revision},
		{name: "adapter_trusted_caller_unsanitized", trustedCaller: true, unsanitized: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			defaultScreener := &revisionScreener{
				mockScreener: mockScreener{name: "default-revision"},
				header:       reqcommon.DisaggregatedRevisionHeaderKey,
			}
			customScreener := &revisionScreener{
				mockScreener: mockScreener{name: "custom-revision"},
				header:       customHeader,
			}
			admitter := newMockAdmissionPlugin("routing-trust-admit", nil)
			datalayer.RegisterScopeSpecs([]fwkplugin.Plugin{admitter, defaultScreener, customScreener})
			director, ctx := newSinglePodDirector(t, singlePodSchedulingResult())
			config := NewConfig().
				WithAdmissionPlugins(admitter).
				WithBodyFieldsSanitizationPolicy(tt.policy).
				WithScreeners(defaultScreener, customScreener)
			if !tt.noVerifier {
				config.WithTrustedCallerAuth(auth)
			}
			director.requestControlPlugins = *config
			reqCtx, request := requestHandlingTestRequest(t, "routing-trust")
			reqCtx.TrustedCaller = tt.trustedCaller
			headers := request.Headers
			headers[reqcommon.EPPProfileHeaderKey] = profile
			headers[reqcommon.DisaggregatedRevisionHeaderKey] = revision
			headers[customHeader] = revision
			headers[reqcommon.MMPlaceholderSpansHeaderKey] = revision
			headers["x-unrelated"] = "keep"
			if tt.bodyAuth {
				headers[reqcommon.TrustedCallerAuthHeaderKey] = auth.Sign(profile, request.RawBody)
			}
			if tt.signedRevision != "" {
				routing := url.Values{
					reqcommon.DisaggregatedRevisionHeaderKey: {tt.signedRevision},
					customHeader:                             {tt.signedRevision},
					reqcommon.MMPlaceholderSpansHeaderKey:    {tt.signedRevision},
				}
				headers[reqcommon.TrustedRoutingAuthHeaderKey] = auth.SignRoutingHeaders(profile, routing.Encode(), request.RawBody)
			}
			if tt.unsanitized {
				headers[reqcommon.UnsanitizedBodyHeaderKey] = "true"
			}

			parsed, err := reqCtx.Parser.ParseRequest(ctx, request.RawBody, headers)
			require.NoError(t, err)
			_, err = director.HandleRequest(ctx, reqCtx, parsed.Body)
			require.NoError(t, err)
			for _, screener := range []*revisionScreener{defaultScreener, customScreener} {
				require.NotNil(t, screener.seenHeaders, "%s screener did not run", screener.header)
				for _, header := range []string{screener.header, reqcommon.MMPlaceholderSpansHeaderKey} {
					if tt.want == "" {
						assert.NotContains(t, screener.seenHeaders, header, "header at screener boundary")
					} else {
						assert.Equal(t, tt.want, screener.seenHeaders[header], "%s at screener boundary", header)
					}
				}
				assert.Equal(t, "keep", screener.seenHeaders["x-unrelated"])
			}
		})
	}
}

// Without a screener the token-producer is the only reader of the placeholder
// spans, and the gateway's trust policy still decides whether it sees them.
func TestDirectorHandleRequestPlaceholderSpansWithoutScreeners(t *testing.T) {
	const profile = "prefill"
	const spans = "1:3:image:h-img"
	auth, err := reqcommon.NewTrustedCallerAuth([][]byte{make([]byte, 32)}, 0)
	require.NoError(t, err)
	body := []byte(`{"model":"m","token_ids":[1,9,2],"content_parts":[{"type":"image_url","url":"https://example.com/a.png","uuid":"h-img"}]}`)
	for _, tc := range []struct {
		name        string
		signedSpans string
		want        []uint32
	}{
		{name: "signed", signedSpans: spans, want: []uint32{1, 9, 9, 9, 2}},
		{name: "unsigned", want: []uint32{1, 9, 2}},
		{name: "signed_for_other_spans", signedSpans: "1:2:image:h-img", want: []uint32{1, 9, 2}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			producer, err := tokenizer.PluginFactory(tokenizer.PluginType, fwkplugin.StrictDecoder(json.RawMessage(`{"backend":"estimate"}`)), fwkplugin.NewEppHandle(t.Context(), nil))
			require.NoError(t, err)
			director, ctx := newSinglePodDirector(t, singlePodSchedulingResult())
			director.requestControlPlugins.WithTrustedCallerAuth(auth).WithDataProducerPlugins(producer.(fwkrh.DataProducer))
			headers := map[string]string{
				reqcommon.RequestIDHeaderKey:          tc.name,
				":path":                               reqcommon.PathVLLMGenerate,
				reqcommon.EPPProfileHeaderKey:         profile,
				reqcommon.MMPlaceholderSpansHeaderKey: spans,
			}
			if tc.signedSpans != "" {
				routing := url.Values{reqcommon.MMPlaceholderSpansHeaderKey: {tc.signedSpans}}
				headers[reqcommon.TrustedRoutingAuthHeaderKey] = auth.SignRoutingHeaders(profile, routing.Encode(), body)
			}
			reqCtx := &RequestContext{Request: &Request{ID: tc.name, Headers: headers, RawBody: body}, Parser: vllmhttp.NewVllmHTTPParser()}
			parsed, err := reqCtx.Parser.ParseRequest(ctx, body, headers)
			require.NoError(t, err)
			_, err = director.HandleRequest(ctx, reqCtx, parsed.Body)
			require.NoError(t, err)

			tokenized := reqCtx.SchedulingRequest.Body.TokenizedRequest
			require.NotNil(t, tokenized)
			assert.Equal(t, tc.want, tokenized.Prompts[0].TokenIDs)
			assert.Equal(t, len(tc.want) == 5, len(tokenized.Prompts[0].MultiModalFeatures) == 1)
		})
	}
}

// A call that is known from its headers alone is routed when a trusted caller set
// them and the EPP has nothing to write into the body. Otherwise the caller is
// asked to send it again for the body path.
func TestDirectorHandleRequestHeadersOnly(t *testing.T) {
	const profile = "encode"
	auth, err := reqcommon.NewTrustedCallerAuth([][]byte{make([]byte, 32)}, 0)
	require.NoError(t, err)
	signed := url.Values{reqcommon.MMHashesHeaderKey: {"image:h1,image:h2"}, reqcommon.RequestModelHeaderKey: {"m"}}

	for _, tc := range []struct {
		name       string
		proof      string
		model      string
		trusted    bool
		configure  func(*Director)
		wantReason string // empty when the call is routed
	}{
		{name: "signed", proof: auth.SignRoutingHeadersDigest(profile, signed.Encode(), nil)},
		{name: "trusted_by_the_transport", trusted: true},
		{name: "no_proof", wantReason: "not trusted"},
		{name: "proof_over_a_body", proof: auth.SignRoutingHeaders(profile, signed.Encode(), nil), wantReason: "not trusted"},
		{name: "signed_for_another_model", proof: auth.SignRoutingHeadersDigest(profile, signed.Encode(), nil), model: "other", wantReason: "not trusted"},
		{name: "priority_goes_into_the_body", trusted: true, configure: func(d *Director) { d.requestControlPlugins.propagatePriority = true }, wantReason: "priority"},
		{name: "model_is_rewritten", trusted: true, configure: func(d *Director) {
			d.datastore.(datastore.Datastore).ModelRewriteSet(&v1alpha2.InferenceModelRewrite{
				ObjectMeta: metav1.ObjectMeta{Name: "rewrite", Namespace: "default"},
				Spec: v1alpha2.InferenceModelRewriteSpec{Rules: []v1alpha2.InferenceModelRewriteRule{{
					Matches: []v1alpha2.Match{{Model: &v1alpha2.ModelMatch{Value: "m"}}},
					Targets: []v1alpha2.TargetModel{{ModelRewrite: "m-v2"}},
				}}},
			})
		}, wantReason: "model name"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			director, ctx := newSinglePodDirector(t, singlePodSchedulingResult())
			director.requestControlPlugins.WithTrustedCallerAuth(auth)
			if tc.configure != nil {
				tc.configure(director)
			}
			headers := map[string]string{
				":path":                         vllmpb.Inference_Generate_FullMethodName,
				reqcommon.EPPProfileHeaderKey:   profile,
				reqcommon.MMHashesHeaderKey:     signed.Get(reqcommon.MMHashesHeaderKey),
				reqcommon.RequestModelHeaderKey: cmp.Or(tc.model, "m"),
			}
			if tc.proof != "" {
				headers[reqcommon.TrustedRoutingAuthHeaderKey] = tc.proof
			}
			parser := vllminference.NewVllmInferenceParser()
			parsed, err := parser.ParseRequestHeaders(ctx, headers)
			require.NoError(t, err)
			reqCtx := &RequestContext{Request: &Request{ID: tc.name, Headers: headers}, Parser: parser, TrustedCaller: tc.trusted, RequestSize: 1 << 24}
			_, err = director.HandleRequest(ctx, reqCtx, parsed.Body)
			if tc.wantReason != "" {
				var refused errcommon.Error
				require.ErrorAs(t, err, &refused)
				assert.Equal(t, errcommon.PreconditionFailed, refused.Code)
				assert.Equal(t, "true", refused.Headers[reqcommon.BodyRequiredHeaderKey])
				assert.Contains(t, refused.Msg, tc.wantReason)
				assert.Nil(t, reqCtx.SchedulingRequest)
				return
			}
			require.NoError(t, err)
			assert.Equal(t, "m", reqCtx.SchedulingRequest.TargetModel)
			assert.Equal(t, map[string][]string{"image": {"h1", "h2"}}, reqCtx.SchedulingRequest.Body.Generate.Features.MMHashes)
			assert.Equal(t, 1<<24, reqCtx.RequestSize)
			assert.Nil(t, reqCtx.Request.RawBody)
		})
	}
}

// The session drops RawBody long before it ends, and the proofs verified over
// that body must not keep its bytes in memory.
func TestDirectorHandleRequestReleasesRawBody(t *testing.T) {
	const profile = "prefill"
	const spans = "0:2:image:h-img"
	auth, err := reqcommon.NewTrustedCallerAuth([][]byte{make([]byte, 32)}, 0)
	require.NoError(t, err)
	director, ctx := newSinglePodDirector(t, singlePodSchedulingResult())
	director.requestControlPlugins.WithTrustedCallerAuth(auth)

	// Only the Request outlives the call.
	handle := func() (*Request, weak.Pointer[byte]) {
		body := []byte(`{"model":"m","prompt":"p","kv_transfer_params":{"do_remote_decode":true}}`)
		routing := url.Values{reqcommon.MMPlaceholderSpansHeaderKey: {spans}}
		request := &Request{ID: "release", RawBody: body, Headers: map[string]string{
			reqcommon.RequestIDHeaderKey:          "release",
			":path":                               "/v1/completions",
			reqcommon.EPPProfileHeaderKey:         profile,
			reqcommon.TrustedCallerAuthHeaderKey:  auth.Sign(profile, body),
			reqcommon.TrustedRoutingAuthHeaderKey: auth.SignRoutingHeaders(profile, routing.Encode(), body),
			reqcommon.MMPlaceholderSpansHeaderKey: spans,
		}}
		reqCtx := &RequestContext{Request: request, Parser: openai.NewOpenAIParser()}
		parsed, err := reqCtx.Parser.ParseRequest(ctx, body, request.Headers)
		require.NoError(t, err)
		_, err = director.HandleRequest(ctx, reqCtx, parsed.Body)
		require.NoError(t, err)
		return request, weak.Make(&body[0])
	}
	request, body := handle()
	request.RawBody = nil
	runtime.GC()
	assert.Nil(t, body.Value())
	runtime.KeepAlive(request)
}

func TestConfigAddPluginsCollectsScreeners(t *testing.T) {
	screener := &mockScreener{name: "candidate-screener", screen: func(endpoints []fwksched.Endpoint) []fwksched.Endpoint {
		return endpoints
	}}
	config := NewConfig()

	config.AddPlugins(screener)

	require.Len(t, config.screeners, 1)
	assert.Same(t, screener, config.screeners[0])
	var _ fwkrh.Screener = screener
}

func TestRunScreenersIntersectsIndependentSubsets(t *testing.T) {
	endpoints := []fwksched.Endpoint{
		candidateEndpoint("a"),
		candidateEndpoint("b"),
		candidateEndpoint("c"),
	}
	secondInput := []fwksched.Endpoint(nil)
	config := NewConfig().WithScreeners(
		&mockScreener{name: "drop-a", screen: func(endpoints []fwksched.Endpoint) []fwksched.Endpoint {
			return endpoints[1:]
		}},
		&mockScreener{name: "keep-c", screen: func(endpoints []fwksched.Endpoint) []fwksched.Endpoint {
			secondInput = append(secondInput, endpoints...)
			return endpoints[2:]
		}},
	)
	director := &Director{requestControlPlugins: *config}

	result, err := director.runScreeners(context.Background(), &fwksched.InferenceRequest{}, endpoints)
	require.NoError(t, err)

	require.Len(t, secondInput, 3)
	assert.Equal(t, "a", secondInput[0].GetMetadata().Name)
	require.Len(t, result, 1)
	assert.Equal(t, "c", result[0].GetMetadata().Name)
}

func TestRunScreenersAllObserveOriginalSetAfterEmptyResult(t *testing.T) {
	endpoints := []fwksched.Endpoint{candidateEndpoint("a"), candidateEndpoint("b")}
	secondCalled := false
	config := NewConfig().WithScreeners(
		&mockScreener{name: "empty", screen: func([]fwksched.Endpoint) []fwksched.Endpoint {
			return nil
		}},
		&mockScreener{name: "observe", screen: func(got []fwksched.Endpoint) []fwksched.Endpoint {
			secondCalled = true
			require.Len(t, got, len(endpoints))
			return got
		}},
	)
	director := &Director{requestControlPlugins: *config}

	result, err := director.runScreeners(context.Background(), &fwksched.InferenceRequest{}, endpoints)
	require.NoError(t, err)

	assert.True(t, secondCalled)
	assert.Empty(t, result)
}

func TestRunScreenersIsolatesPluginInputs(t *testing.T) {
	endpoints := []fwksched.Endpoint{candidateEndpoint("a"), candidateEndpoint("b")}
	var secondInput []fwksched.Endpoint
	config := NewConfig().WithScreeners(
		&mockScreener{name: "mutate-input", screen: func(got []fwksched.Endpoint) []fwksched.Endpoint {
			got[0] = candidateEndpoint("replacement")
			return got
		}},
		&mockScreener{name: "observe", screen: func(got []fwksched.Endpoint) []fwksched.Endpoint {
			secondInput = append(secondInput, got...)
			return got
		}},
	)
	director := &Director{requestControlPlugins: *config}

	_, err := director.runScreeners(context.Background(), &fwksched.InferenceRequest{}, endpoints)
	require.NoError(t, err)

	require.Len(t, secondInput, 2)
	assert.Equal(t, "a", secondInput[0].GetMetadata().Name)
	assert.Equal(t, "a", endpoints[0].GetMetadata().Name)
}

func candidateEndpoint(name string) fwksched.Endpoint {
	return fwksched.NewEndpoint(&fwkdl.EndpointMetadata{
		ID:   types.NamespacedName{Namespace: "default", Name: name},
		Name: name,
	}, nil, nil)
}

func TestDisaggregatedSetRolloutScreener_ImmediateResponseRevisionHeader(t *testing.T) {
	ctx := logutil.NewTestLoggerIntoContext(context.Background())

	const (
		revisionHeader = "x-llm-d-disagg-revision"
		revisionLabel  = "disaggregatedset.x-k8s.io/revision"
	)
	params := `{
		"scope": {"labelSelector": "disaggregatedset.x-k8s.io/name=my-set"},
		"revisionGating": {
			"revisionHeaderName": "x-llm-d-disagg-revision",
			"revisionLabelKey": "disaggregatedset.x-k8s.io/revision",
			"roleLabelKey": "disaggregatedset.x-k8s.io/role",
			"mode": "disabled"
		}
	}`
	screenerPlugin, err := disaggregatedsetrollout.Factory("rollout", json.NewDecoder(strings.NewReader(params)), fwkplugin.NewEppHandle(ctx, nil))
	require.NoError(t, err)

	scheduleResult := &fwksched.SchedulingResult{
		PrimaryProfileName: "decode",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"decode": {
				TargetEndpoints: []fwksched.Endpoint{
					&fwksched.ScoredEndpoint{
						Endpoint: fwksched.NewEndpoint(&fwkdl.EndpointMetadata{
							Address: "192.168.1.100",
							Port:    "8000",
							ID:      types.NamespacedName{Name: "decode-rev-b", Namespace: "default"},
							Labels:  map[string]string{revisionLabel: "rev-b"},
						}, nil, nil),
					},
				},
			},
		},
	}

	t.Run("204_conditional_decode_miss_stamps_revision", func(t *testing.T) {
		gate := &mockPreRequestPlugin{
			name: "gate",
			modifyFn: func(r *fwksched.InferenceRequest) {
				fwkrh.PutConditionalDecodeDecision(r, fwkrh.ConditionalDecodeMiss)
			},
			produces: map[fwkplugin.DataKey]any{fwkrh.ConditionalDecodeHandledAttributeKey: fwkrh.ConditionalDecodeForward},
		}
		cfg := NewConfig()
		cfg.AddPlugins(screenerPlugin, gate)
		dir := &Director{requestControlPlugins: *cfg}

		headers := map[string]string{routing.PreferHeader: routing.PreferIfAvailable}
		reqCtx := &RequestContext{
			Request:           &Request{Headers: headers},
			SchedulingRequest: &fwksched.InferenceRequest{RequestID: "req-204-rollout", Headers: headers},
		}

		_, err := dir.prepareRequest(ctx, reqCtx, scheduleResult)
		require.NoError(t, err)
		assert.Equal(t, http.StatusNoContent, reqCtx.AnswerStatus)
		assert.Equal(t, AnswerReasonCacheMiss, reqCtx.AnswerReason)
		assert.Equal(t, "rev-b", reqCtx.AnswerHeaders[revisionHeader])
	})

	t.Run("412_default_deny_stamps_revision", func(t *testing.T) {
		cfg := NewConfig()
		cfg.AddPlugins(screenerPlugin)
		dir := &Director{requestControlPlugins: *cfg}

		headers := map[string]string{routing.PreferHeader: routing.PreferIfAvailable}
		reqCtx := &RequestContext{
			Request:           &Request{Headers: headers},
			SchedulingRequest: &fwksched.InferenceRequest{RequestID: "req-412-rollout", Headers: headers},
		}

		_, err := dir.prepareRequest(ctx, reqCtx, scheduleResult)
		var e errcommon.Error
		require.ErrorAs(t, err, &e)
		assert.Equal(t, errcommon.PreconditionFailed, e.Code)
		assert.Equal(t, "rev-b", e.Headers[revisionHeader])
	})
}
