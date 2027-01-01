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

package disagg

import (
	"context"
	"encoding/json"
	"fmt"
	"net"
	"strings"
	"testing"

	"github.com/go-logr/logr"
	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	k8stypes "k8s.io/apimachinery/pkg/types"

	sglangapiv1 "github.com/llm-d/llm-d-router/pkg/common/grpc/sglang/gen/apiv1"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/gen/vllmpb"
	metricsutil "github.com/llm-d/llm-d-router/pkg/common/observability/metrics"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/inflightload"
	tokenproducer "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/tokenizer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
	"github.com/llm-d/llm-d-router/test/utils"
)

// ── Shared test helpers ──────────────────────────────────────────────────────

const (
	testPodPort = "8000"

	// DefaultPrefillProfile is the scheduling default these tests configure
	// handlers with.
	DefaultPrefillProfile = scheduling.DefaultPrefillProfile

	// Custom profile names for testing user-defined configurations.
	customDecodeProfile  = "my-decode"
	customPrefillProfile = "my-prefill"
	customEncodeProfile  = "my-encode"

	// Test prompts
	testLongPrompt = "hello world hello world hello world"
)

func makeEndpoint(nsn k8stypes.NamespacedName, ip, port string, labels map[string]string) scheduling.Endpoint {
	return scheduling.NewEndpoint(
		&fwkdl.EndpointMetadata{ID: nsn, Address: ip, Port: port, Labels: labels},
		nil,
		fwkdl.NewAttributes(),
	)
}

func makeProfileRunResult(names ...string) *scheduling.ProfileRunResult {
	eps := make([]scheduling.Endpoint, 0, len(names))
	for i, name := range names {
		eps = append(eps, makeEndpoint(
			k8stypes.NamespacedName{Namespace: "default", Name: name},
			fmt.Sprintf("10.0.0.%d", i+1), testPodPort, nil,
		))
	}
	return &scheduling.ProfileRunResult{TargetEndpoints: eps}
}

type mockProfile struct{}

func (p *mockProfile) Run(_ context.Context, _ *scheduling.InferenceRequest, _ []scheduling.Endpoint) (*scheduling.ProfileRunResult, error) {
	return &scheduling.ProfileRunResult{}, nil
}

func profileNames(m map[string]scheduling.SchedulerProfile) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	return out
}

// completionsRequest builds a text-only InferenceRequest. The tokenized prompt
// carries len(prompt)/averageCharactersPerToken token IDs, which the decider reads
// as the input token count.
func completionsRequest(prompt string) *scheduling.InferenceRequest {
	return &scheduling.InferenceRequest{
		Body: &fwkrequest.InferenceRequestBody{
			Completions:      &fwkrequest.CompletionsRequest{Prompt: fwkrequest.Prompt{Raw: prompt}},
			TokenizedRequest: &fwkrequest.TokenizedRequest{Prompts: []fwkrequest.PromptTokens{{TokenIDs: make([]uint32, len(prompt)/averageCharactersPerToken)}}},
		},
	}
}

// chatRequest builds a chat-completions InferenceRequest, populating the
// tokenized prompt with one multimodal feature per requested modality so
// that multimodal detection (which reads TokenizedRequest) is exercised.
func chatRequest(hasImage, hasVideo, hasAudio bool) *scheduling.InferenceRequest {
	blocks := []fwkrequest.ContentBlock{{Type: "text", Text: "describe this"}}
	var features []fwkrequest.MultiModalFeature
	if hasImage {
		blocks = append(blocks, fwkrequest.ContentBlock{Type: "image_url", ImageURL: fwkrequest.ImageBlock{URL: "https://example.com/img.jpg"}})
		features = append(features, fwkrequest.MultiModalFeature{Modality: reqcommon.ModalityImage})
	}
	if hasVideo {
		blocks = append(blocks, fwkrequest.ContentBlock{Type: "video_url"})
		features = append(features, fwkrequest.MultiModalFeature{Modality: reqcommon.ModalityImage})
	}
	if hasAudio {
		blocks = append(blocks, fwkrequest.ContentBlock{Type: "input_audio"})
		features = append(features, fwkrequest.MultiModalFeature{Modality: reqcommon.ModalityImage})
	}
	body := &fwkrequest.InferenceRequestBody{
		ChatCompletions: (&fwkrequest.ChatCompletionsRequest{}).WithMessages([]fwkrequest.Message{{Role: "user", Content: fwkrequest.Content{Structured: blocks}}}),
	}
	if len(features) > 0 {
		body.TokenizedRequest = &fwkrequest.TokenizedRequest{Prompts: []fwkrequest.PromptTokens{{MultiModalFeatures: features}}}
	}
	return &scheduling.InferenceRequest{Body: body}
}

// withPrompt adds a completions body to a chat request and sets the input token
// count (len(prompt)/averageCharactersPerToken) on the tokenized prompt, preserving
// any existing multimodal features.
func withPrompt(req *scheduling.InferenceRequest, prompt string) *scheduling.InferenceRequest {
	req.Body.Completions = &fwkrequest.CompletionsRequest{Prompt: fwkrequest.Prompt{Raw: prompt}}
	if req.Body.TokenizedRequest == nil {
		req.Body.TokenizedRequest = &fwkrequest.TokenizedRequest{}
	}
	tokenIDs := make([]uint32, len(prompt)/averageCharactersPerToken)
	if len(req.Body.TokenizedRequest.Prompts) > 0 {
		req.Body.TokenizedRequest.Prompts[0].TokenIDs = tokenIDs
	} else {
		req.Body.TokenizedRequest.Prompts = []fwkrequest.PromptTokens{{TokenIDs: tokenIDs}}
	}
	return req
}

// injectPrefixCache sets prefix-cache match info on the decode endpoint for decider evaluation.
func injectPrefixCache(profileResults map[string]*scheduling.ProfileRunResult, cachedTokens, inputTokens int) {
	res, ok := profileResults[defaultDecodeProfile]
	if !ok || res == nil {
		return
	}
	for _, ep := range res.TargetEndpoints {
		ep.Put(attrprefix.PrefixCacheMatchInfoDataKey,
			attrprefix.NewPrefixCacheMatchInfo(cachedTokens, inputTokens, 1))
	}
}

// handleWithDeciders creates a plugin handle pre-loaded with all decider types.
func handleWithDeciders(ctx context.Context) plugin.Handle {
	h := plugin.NewEppHandle(ctx, nil, plugin.WithMetricsRecorder(prometheus.NewRegistry()))
	p1, _ := NewPrefixBasedPDDecider(PrefixBasedPDDeciderConfig{NonCachedTokens: 4})
	h.AddPlugin(PrefixBasedPDDeciderPluginType, p1)
	h.AddPlugin(AlwaysDisaggPDDeciderPluginType, newAlwaysDisaggPDDecider())
	h.AddPlugin(AlwaysDisaggMulimodalPluginType, NewAlwaysDisaggEncodeDecider())
	return h
}

type mockEncodeDecider struct {
	allow bool
	asked []scheduling.Endpoint
}

func (m *mockEncodeDecider) TypedName() plugin.TypedName { return plugin.TypedName{} }

func (m *mockEncodeDecider) disaggregate(_ context.Context, _ *scheduling.InferenceRequest, endpoint scheduling.Endpoint) bool {
	m.asked = append(m.asked, endpoint)
	return m.allow
}

type mockPDDecider struct {
	allow bool
}

func (m *mockPDDecider) TypedName() plugin.TypedName { return plugin.TypedName{} }

func (m *mockPDDecider) disaggregate(_ context.Context, _ *scheduling.InferenceRequest, _ scheduling.Endpoint) bool {
	return m.allow
}

// consumingDecider declares its own data dependencies and disaggregates when
// the request attribute under read is true.
type consumingDecider struct {
	deps plugin.DataDependencies
	read plugin.DataKey
}

func (d *consumingDecider) TypedName() plugin.TypedName { return plugin.TypedName{} }

func (d *consumingDecider) Consumes() plugin.DataDependencies { return d.deps }

func (d *consumingDecider) disaggregate(_ context.Context, request *scheduling.InferenceRequest, _ scheduling.Endpoint) bool {
	allow, _ := scheduling.ReadRequestAttribute[bool](request, d.read)
	return allow
}

// ── Helper function tests ────────────────────────────────────────────────────

func TestHasMultimodalContent(t *testing.T) {
	tests := []struct {
		name     string
		req      *scheduling.InferenceRequest
		expected bool
	}{
		{"nil request", nil, false},
		{"nil body", &scheduling.InferenceRequest{Body: nil}, false},
		{"nil tokenized prompt", &scheduling.InferenceRequest{Body: &fwkrequest.InferenceRequestBody{}}, false},
		{"empty multimodal features", &scheduling.InferenceRequest{
			Body: &fwkrequest.InferenceRequestBody{TokenizedRequest: &fwkrequest.TokenizedRequest{}},
		}, false},
		{"text only", chatRequest(false, false, false), false},
		{"image", chatRequest(true, false, false), true},
		{"video", chatRequest(false, true, false), true},
		{"audio", chatRequest(false, false, true), true},
		{"feature present", &scheduling.InferenceRequest{
			Body: &fwkrequest.InferenceRequestBody{
				TokenizedRequest: &fwkrequest.TokenizedRequest{
					Prompts: []fwkrequest.PromptTokens{{MultiModalFeatures: []fwkrequest.MultiModalFeature{{Modality: reqcommon.ModalityImage}}}},
				},
			},
		}, true},
		{"all types", chatRequest(true, true, true), true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.expected, hasMultimodalContent(tt.req))
		})
	}
}

// ── TypedName / WithName ─────────────────────────────────────────────────────

func TestHandler_TypedName(t *testing.T) {
	h := NewDisaggProfileHandler(defaultDecodeProfile, "", defaultEncodeProfile, nil, nil)
	assert.Equal(t, DisaggProfileHandlerType, h.TypedName().Type)
	assert.Empty(t, h.TypedName().Name)

	h.WithName("my-handler")
	assert.Equal(t, "my-handler", h.TypedName().Name)
	assert.Equal(t, DisaggProfileHandlerType, h.TypedName().Type)
}

// ── Factory tests ─────────────────────────────────────────────────────────────

func TestHandlerFactory(t *testing.T) {
	ctx := utils.NewTestContext(t)
	handle := handleWithDeciders(ctx)

	tests := []struct {
		name      string
		params    map[string]any
		expectErr bool
	}{
		// decode-only (no prefill, no encode)
		{"decode only defaults", map[string]any{}, false},

		// P/D style (prefill + decode)
		{"PD style", map[string]any{
			"deciders": map[string]any{"prefill": AlwaysDisaggPDDeciderPluginType},
		}, false},
		{"PD custom profiles", map[string]any{
			"profiles": map[string]any{"decode": "my-decode", "prefill": "my-prefill"},
			"deciders": map[string]any{"prefill": PrefixBasedPDDeciderPluginType},
		}, false},

		// E/PD style (encode + decode)
		{"EPD style", map[string]any{
			"profiles": map[string]any{"encode": "encode"},
		}, false},
		{"EPD with encode decider", map[string]any{
			"profiles": map[string]any{"encode": "encode"},
			"deciders": map[string]any{"encode": AlwaysDisaggMulimodalPluginType},
		}, false},

		// E/P/D style (all three)
		{"full EPD", map[string]any{
			"profiles": map[string]any{"prefill": "prefill", "encode": "encode"},
			"deciders": map[string]any{
				"prefill": PrefixBasedPDDeciderPluginType,
				"encode":  AlwaysDisaggMulimodalPluginType,
			},
		}, false},

		// decider errors
		{"prefill without pdDecider is ok (stage inactive)", map[string]any{
			"profiles": map[string]any{"prefill": "prefill"},
		}, false},
		{"unknown pdDecider", map[string]any{
			"profiles": map[string]any{"prefill": "prefill"},
			"deciders": map[string]any{"prefill": "INVALID"},
		}, true},
		{"unknown encodeDecider", map[string]any{
			"deciders": map[string]any{"encode": "INVALID"},
		}, true},
		{"unknown field is rejected", map[string]any{
			"profiles":     map[string]any{"decode": "decode"},
			"unknownField": "ignored",
		}, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			b, _ := json.Marshal(tt.params)
			p, err := HandlerFactory("h", plugin.StrictDecoder(b), handle)
			if tt.expectErr {
				assert.Error(t, err)
				assert.Nil(t, p)
			} else {
				assert.NoError(t, err)
				assert.NotNil(t, p)
			}
		})
	}
}

func TestHandler_Consumes_PrefixMatchInfoProducerName(t *testing.T) {
	const preciseName = "precise-prefix-cache-producer"

	prefixDecider := func(t *testing.T, producerName string) deciderPlugin {
		t.Helper()
		decider, err := NewPrefixBasedPDDecider(PrefixBasedPDDeciderConfig{
			NonCachedTokens:             4,
			PrefixMatchInfoProducerName: producerName,
		})
		require.NoError(t, err)
		return decider
	}

	tests := []struct {
		name        string
		pdDecider   func(t *testing.T) deciderPlugin
		expectedKey plugin.DataKey
	}{
		{
			name:        "nil pd decider",
			pdDecider:   func(*testing.T) deciderPlugin { return nil },
			expectedKey: attrprefix.PrefixCacheMatchInfoDataKey,
		},
		{
			name:        "decider that does not select a prefix producer",
			pdDecider:   func(*testing.T) deciderPlugin { return newAlwaysDisaggPDDecider() },
			expectedKey: attrprefix.PrefixCacheMatchInfoDataKey,
		},
		{
			name:        "empty prefixMatchInfoProducerName",
			pdDecider:   func(t *testing.T) deciderPlugin { return prefixDecider(t, "") },
			expectedKey: attrprefix.PrefixCacheMatchInfoDataKey,
		},
		{
			name:        "named prefixMatchInfoProducerName",
			pdDecider:   func(t *testing.T) deciderPlugin { return prefixDecider(t, preciseName) },
			expectedKey: attrprefix.PrefixCacheMatchInfoDataKey.WithNonEmptyProducerName(preciseName),
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			handler := NewDisaggProfileHandler(
				defaultDecodeProfile, DefaultPrefillProfile, defaultEncodeProfile,
				tt.pdDecider(t), nil,
			)

			consumed := handler.Consumes()
			assert.Contains(t, consumed.Required, tt.expectedKey)
			assert.Contains(t, consumed.Required, tokenproducer.TokenizedPromptDataKey)
			if tt.expectedKey != attrprefix.PrefixCacheMatchInfoDataKey {
				assert.NotContains(t, consumed.Required, attrprefix.PrefixCacheMatchInfoDataKey)
			}
		})
	}
}

func TestHandler_Consumes_MergesDeciderDeclarations(t *testing.T) {
	pdRequired := plugin.NewDataKey("pd-required", "")
	pdOptional := plugin.NewDataKey("pd-optional", "")
	encodeRequired := plugin.NewDataKey("encode-required", "")
	encodeOptional := plugin.NewDataKey("encode-optional", "")
	// Optional for the prefill decider, required by the encode decider.
	shared := plugin.NewDataKey("shared", "")

	handler := NewDisaggProfileHandler(
		defaultDecodeProfile, DefaultPrefillProfile, defaultEncodeProfile,
		&consumingDecider{deps: plugin.DataDependencies{
			Required: map[plugin.DataKey]any{pdRequired: false},
			Optional: map[plugin.DataKey]any{pdOptional: false, shared: false},
		}},
		&consumingDecider{deps: plugin.DataDependencies{
			Required: map[plugin.DataKey]any{encodeRequired: false, shared: false},
			Optional: map[plugin.DataKey]any{encodeOptional: false},
		}},
	)

	consumed := handler.Consumes()
	for _, key := range []plugin.DataKey{pdRequired, encodeRequired, shared} {
		assert.Contains(t, consumed.Required, key)
	}
	for _, key := range []plugin.DataKey{pdOptional, encodeOptional} {
		assert.Contains(t, consumed.Optional, key)
	}
	assert.NotContains(t, consumed.Optional, shared, "a key one decider requires is required")
}

// The scheduler hands Pick a request confined to the handler's declarations,
// so an attribute a decider declares must be readable through it.
func TestHandler_Pick_DeciderReadsDeclaredAttributeThroughScope(t *testing.T) {
	ctx := utils.NewTestContext(t)
	gate := plugin.NewDataKey("prefill-gate", "")

	for _, tt := range []struct {
		name string
		deps plugin.DataDependencies
	}{
		{name: "required", deps: plugin.DataDependencies{Required: map[plugin.DataKey]any{gate: false}}},
		{name: "optional", deps: plugin.DataDependencies{Optional: map[plugin.DataKey]any{gate: false}}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			h := NewDisaggProfileHandler(defaultDecodeProfile, DefaultPrefillProfile, "",
				&consumingDecider{deps: tt.deps, read: gate}, nil).WithName("scoped-handler-" + tt.name)
			datalayer.RegisterScopeSpecs([]plugin.Plugin{h})

			req := completionsRequest(testLongPrompt)
			req.PutAttribute(gate, true)
			scoped, violations := datalayer.ScopeRequest(logr.Discard(), "ProfilePicker", h, req)

			got := h.Pick(ctx, scoped,
				map[string]scheduling.SchedulerProfile{
					defaultDecodeProfile:  &mockProfile{},
					DefaultPrefillProfile: &mockProfile{},
				},
				map[string]*scheduling.ProfileRunResult{defaultDecodeProfile: makeProfileRunResult("pod1")})

			assert.ElementsMatch(t, []string{DefaultPrefillProfile}, profileNames(got))
			require.NoError(t, violations.Write())
		})
	}
}

func TestHandlerFactory_InvalidJSON(t *testing.T) {
	ctx := utils.NewTestContext(t)
	handle := handleWithDeciders(ctx)
	for _, raw := range []string{`{"deciders": `} {
		p, err := HandlerFactory("h", plugin.StrictDecoder(json.RawMessage(raw)), handle)
		assert.Error(t, err)
		assert.Nil(t, p)
	}
}

// ── P/D Pick tests ───────────────────────────────────────────────────────────

func TestHandler_Pick_PD(t *testing.T) {
	ctx := utils.NewTestContext(t)
	const prompt = "hello world hello world hello world" // ~8 tokens

	profiles := map[string]scheduling.SchedulerProfile{
		defaultDecodeProfile:  &mockProfile{},
		DefaultPrefillProfile: &mockProfile{},
	}

	tests := []struct {
		name            string
		nonCachedTokens int
		cachedTokens    int
		profileResults  map[string]*scheduling.ProfileRunResult
		want            []string
	}{
		{
			name:            "decode not run → run decode",
			nonCachedTokens: 4,
			profileResults:  map[string]*scheduling.ProfileRunResult{},
			want:            []string{defaultDecodeProfile},
		},
		{
			name:            "decode failed → done",
			nonCachedTokens: 4,
			profileResults:  map[string]*scheduling.ProfileRunResult{defaultDecodeProfile: nil},
			want:            []string{},
		},
		{
			name:            "all profiles done → done",
			nonCachedTokens: 4,
			profileResults: map[string]*scheduling.ProfileRunResult{
				defaultDecodeProfile:  makeProfileRunResult("pod1"),
				DefaultPrefillProfile: makeProfileRunResult("pod2"),
			},
			want: []string{},
		},
		{
			name:            "enough uncached tokens → run prefill",
			nonCachedTokens: 4, cachedTokens: 2,
			profileResults: map[string]*scheduling.ProfileRunResult{
				defaultDecodeProfile: makeProfileRunResult("pod1"),
			},
			want: []string{DefaultPrefillProfile},
		},
		{
			name:            "short uncached suffix → skip prefill",
			nonCachedTokens: 4, cachedTokens: 5,
			profileResults: map[string]*scheduling.ProfileRunResult{
				defaultDecodeProfile: makeProfileRunResult("pod1"),
			},
			want: []string{},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			decider, err := NewPrefixBasedPDDecider(PrefixBasedPDDeciderConfig{NonCachedTokens: tt.nonCachedTokens})
			assert.NoError(t, err)

			h := NewDisaggProfileHandler(defaultDecodeProfile, DefaultPrefillProfile, "",
				decider, nil)

			// Fresh request per subtest: the decider memoizes its decision on
			// the request attribute store, and sharing one request across cases
			// would let an earlier subtest's memo leak into a later one.
			req := completionsRequest(prompt)
			inputTokens := len(req.Body.Completions.Prompt.Raw) / averageCharactersPerToken
			injectPrefixCache(tt.profileResults, tt.cachedTokens, inputTokens)

			got := h.Pick(ctx, req, profiles, tt.profileResults)
			assert.ElementsMatch(t, tt.want, profileNames(got))
		})
	}
}

func TestHandler_Pick_PD_InputTokenError(t *testing.T) {
	ctx := utils.NewTestContext(t)
	// Request with neither Completions nor ChatCompletions → getUserInputLenInTokens fails.
	req := &scheduling.InferenceRequest{
		Body: &fwkrequest.InferenceRequestBody{},
	}
	profiles := map[string]scheduling.SchedulerProfile{
		defaultDecodeProfile:  &mockProfile{},
		DefaultPrefillProfile: &mockProfile{},
	}
	results := map[string]*scheduling.ProfileRunResult{
		defaultDecodeProfile: makeProfileRunResult("pod1"),
	}

	decider, err := NewPrefixBasedPDDecider(PrefixBasedPDDeciderConfig{NonCachedTokens: 1})
	assert.NoError(t, err)
	h := NewDisaggProfileHandler(defaultDecodeProfile, DefaultPrefillProfile, "",
		decider, nil)

	got := h.Pick(ctx, req, profiles, results)
	assert.Empty(t, got, "should return empty map on input token estimation error")
}

func TestHandler_Pick_PD_Series(t *testing.T) {
	ctx := context.Background()
	const (
		shortPrompt = "hello world, hello world!"
		longPrompt  = "hello world, hello world! and some additional padding text here"
	)

	profiles := map[string]scheduling.SchedulerProfile{
		defaultDecodeProfile:  &mockProfile{},
		DefaultPrefillProfile: &mockProfile{},
	}
	tests := []struct {
		name            string
		nonCachedTokens int
		steps           []struct {
			prompt       string
			cachedTokens int
			want         []string
		}
	}{
		{
			name:            "same request twice: first disaggregates, second hits cache",
			nonCachedTokens: 2,
			steps: []struct {
				prompt       string
				cachedTokens int
				want         []string
			}{
				{shortPrompt, 0, []string{DefaultPrefillProfile}},
				{shortPrompt, len(shortPrompt) / averageCharactersPerToken, []string{}},
			},
		},
		{
			name:            "short then long: long triggers disaggregation",
			nonCachedTokens: 2,
			steps: []struct {
				prompt       string
				cachedTokens int
				want         []string
			}{
				{shortPrompt, 0, []string{DefaultPrefillProfile}},
				{longPrompt, len(shortPrompt) / averageCharactersPerToken, []string{DefaultPrefillProfile}},
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			decider, err := NewPrefixBasedPDDecider(PrefixBasedPDDeciderConfig{NonCachedTokens: tt.nonCachedTokens})
			assert.NoError(t, err)
			h := NewDisaggProfileHandler(defaultDecodeProfile, DefaultPrefillProfile, "",
				decider, nil)

			for _, step := range tt.steps {
				// Fresh request per step: production models each call as its own
				// *InferenceRequest, and the decider's per-request memoization
				// would otherwise return the previous step's decision.
				req := completionsRequest(step.prompt)
				// Fresh results per step to avoid mutation leaking between iterations.
				results := map[string]*scheduling.ProfileRunResult{
					defaultDecodeProfile: makeProfileRunResult("pod1"),
				}
				inputTokens := len(req.Body.Completions.Prompt.Raw) / averageCharactersPerToken
				injectPrefixCache(results, step.cachedTokens, inputTokens)
				got := h.Pick(ctx, req, profiles, results)
				assert.ElementsMatch(t, step.want, profileNames(got))
			}
		})
	}
}

// ── P/D ProcessResults tests ─────────────────────────────────────────────────

func TestHandler_ProcessResults_PD(t *testing.T) {
	tests := []struct {
		name      string
		results   map[string]*scheduling.ProfileRunResult
		expectErr bool
		check     func(*testing.T, *scheduling.SchedulingResult)
	}{
		{
			name:      "decode failed → error",
			results:   map[string]*scheduling.ProfileRunResult{defaultDecodeProfile: nil},
			expectErr: true,
		},
		{
			name: "decode only",
			results: map[string]*scheduling.ProfileRunResult{
				defaultDecodeProfile: makeProfileRunResult("pod1"),
			},
			check: func(t *testing.T, res *scheduling.SchedulingResult) {
				assert.Equal(t, defaultDecodeProfile, res.PrimaryProfileName)
				assert.Contains(t, res.ProfileResults, defaultDecodeProfile)
				assert.NotContains(t, res.ProfileResults, DefaultPrefillProfile)
				assert.Equal(t, testPodPort, res.ProfileResults[defaultDecodeProfile].TargetEndpoints[0].GetMetadata().Port)
			},
		},
		{
			name: "decode + prefill",
			results: map[string]*scheduling.ProfileRunResult{
				defaultDecodeProfile:  makeProfileRunResult("pod1"),
				DefaultPrefillProfile: makeProfileRunResult("pod2"),
			},
			check: func(t *testing.T, res *scheduling.SchedulingResult) {
				assert.Contains(t, res.ProfileResults, defaultDecodeProfile)
				assert.Contains(t, res.ProfileResults, DefaultPrefillProfile)
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			decider, _ := NewPrefixBasedPDDecider(PrefixBasedPDDeciderConfig{})
			h := NewDisaggProfileHandler(defaultDecodeProfile, DefaultPrefillProfile, "",
				decider, nil)

			req := &scheduling.InferenceRequest{Headers: map[string]string{}}
			res, err := h.ProcessResults(context.Background(), req, tt.results)
			if tt.expectErr {
				assert.Error(t, err)
				return
			}
			assert.NoError(t, err)
			tt.check(t, res)
		})
	}
}

// TestHandler_PD_PrefillRequiredButUnavailable exercises the real Pick ->
// ProcessResults sequence (as the scheduler runs them) for the two ways a
// picked prefill profile can end up nil in profileResults: the PD decider
// declining to run it (safe to complete decode-only) versus the profile
// having been picked and run, but finding no endpoint (must fail the
// request rather than silently complete decode-only). Regression test for
// https://github.com/llm-d/llm-d-router/issues/2427: with an always-disagg
// decider and no ready prefill endpoints, requests were completing on
// decode alone instead of failing.
func TestHandler_PD_PrefillRequiredButUnavailable(t *testing.T) {
	ctx := utils.NewTestContext(t)
	profiles := map[string]scheduling.SchedulerProfile{
		defaultDecodeProfile:  &mockProfile{},
		DefaultPrefillProfile: &mockProfile{},
	}
	newDecodeResults := func() map[string]*scheduling.ProfileRunResult {
		return map[string]*scheduling.ProfileRunResult{
			defaultDecodeProfile: makeProfileRunResult("pod1"),
		}
	}

	t.Run("decider declines prefill -> decode-only, no error", func(t *testing.T) {
		req := completionsRequest(testLongPrompt)
		decodeResults := newDecodeResults()
		h := NewDisaggProfileHandler(defaultDecodeProfile, DefaultPrefillProfile, "",
			&mockPDDecider{allow: false}, nil)

		LlmdDisaggDecisionCount.Reset()
		got := h.Pick(ctx, req, profiles, decodeResults)
		assert.ElementsMatch(t, []string{}, profileNames(got), "decider should decline prefill")
		assert.InDelta(t, 1, testutil.ToFloat64(LlmdDisaggDecisionCount.WithLabelValues(
			"", DisaggProfileHandlerType, "unknown", metricsutil.DisaggPathDecodeOnly)), 0)

		res, err := h.ProcessResults(ctx, req, decodeResults)
		assert.NoError(t, err, "a declined prefill stage must not fail the request")
		assert.Contains(t, res.ProfileResults, defaultDecodeProfile)
		assert.NotContains(t, res.ProfileResults, DefaultPrefillProfile)
	})

	t.Run("decider requires prefill, none available -> error", func(t *testing.T) {
		req := completionsRequest(testLongPrompt)
		decodeResults := newDecodeResults()
		h := NewDisaggProfileHandler(defaultDecodeProfile, DefaultPrefillProfile, "",
			newAlwaysDisaggPDDecider(), nil)

		got := h.Pick(ctx, req, profiles, decodeResults)
		assert.ElementsMatch(t, []string{DefaultPrefillProfile}, profileNames(got), "decider should pick prefill")

		// Simulate the scheduler running the picked prefill profile and finding
		// no endpoint: it records a nil result, exactly like a declined stage.
		failedResults := map[string]*scheduling.ProfileRunResult{
			defaultDecodeProfile:  decodeResults[defaultDecodeProfile],
			DefaultPrefillProfile: nil,
		}
		LlmdDisaggDecisionCount.Reset()
		got = h.Pick(ctx, req, profiles, failedResults)
		assert.ElementsMatch(t, []string{}, profileNames(got), "all stages should be done")
		assert.Equal(t, 0, testutil.CollectAndCount(LlmdDisaggDecisionCount),
			"a request rejected for no prefill endpoint must not be counted as a routing decision")

		_, err := h.ProcessResults(ctx, req, failedResults)
		assert.Error(t, err, "a required prefill stage that found no endpoint must fail the request")
	})
}

// The decider sees the prefill endpoint only after the prefill profile ran. If
// it declines the endpoint, the request completes decode-only like any other
// declined prefill, also when the decider is wrapped by another one.
func TestHandler_PD_BusyPrefillPickServesDecodeOnly(t *testing.T) {
	prefixDecider, err := NewPrefixBasedPDDecider(PrefixBasedPDDeciderConfig{NonCachedTokens: 4, PrefillBusyTokens: 1000})
	require.NoError(t, err)
	nixlHealth, err := NewNixlHealthPDDecider(prefixDecider, NixlHealthPDDeciderConfig{})
	require.NoError(t, err)
	profiles := map[string]scheduling.SchedulerProfile{
		defaultDecodeProfile:  &mockProfile{},
		DefaultPrefillProfile: &mockProfile{},
	}

	for _, decider := range []struct {
		name string
		deciderPlugin
	}{
		{"prefix", prefixDecider},
		{"nixl_health", nixlHealth},
		{"kv_compat", newKVCompatDecider(t, prefixDecider, KVCompatPDDeciderParameters{})},
	} {
		for _, tt := range []struct {
			name          string
			prefillTokens int64
			wantPath      string
		}{
			{"busy", 1000, metricsutil.DisaggPathDecodeOnly},
			{"not_busy", 999, metricsutil.DisaggPathPrefillDecode},
		} {
			t.Run(decider.name+"_"+tt.name, func(t *testing.T) {
				ctx := t.Context()
				req := completionsRequest(testLongPrompt)
				h := NewDisaggProfileHandler(defaultDecodeProfile, DefaultPrefillProfile, "", decider.deciderPlugin, nil)
				results := map[string]*scheduling.ProfileRunResult{defaultDecodeProfile: makeProfileRunResult("decode")}
				injectPrefixCache(results, 0, len(testLongPrompt)/averageCharactersPerToken)

				require.Equal(t, []string{DefaultPrefillProfile}, profileNames(h.Pick(ctx, req, profiles, results)))
				results[DefaultPrefillProfile] = makeProfileRunResult("prefill")
				results[DefaultPrefillProfile].TargetEndpoints[0].Put(attrconcurrency.InFlightLoadDataKey, inFlight(tt.prefillTokens))
				LlmdDisaggDecisionCount.Reset()
				assert.Empty(t, h.Pick(ctx, req, profiles, results))
				assert.InDelta(t, 1, testutil.ToFloat64(LlmdDisaggDecisionCount.WithLabelValues(
					"", DisaggProfileHandlerType, "unknown", tt.wantPath)), 0)

				res, err := h.ProcessResults(ctx, req, results)
				require.NoError(t, err)
				if tt.wantPath == metricsutil.DisaggPathDecodeOnly {
					assert.NotContains(t, res.ProfileResults, DefaultPrefillProfile)
					assert.True(t, res.PrefillDeclined)
				} else {
					assert.Contains(t, res.ProfileResults, DefaultPrefillProfile)
					assert.False(t, res.PrefillDeclined)
				}
			})
		}
	}
}

func TestHandler_PrefillFirst_PrefillUnavailableNotCounted(t *testing.T) {
	ctx := utils.NewTestContext(t)
	req := completionsRequest(testLongPrompt)
	profiles := map[string]scheduling.SchedulerProfile{
		defaultDecodeProfile:  &mockProfile{},
		DefaultPrefillProfile: &mockProfile{},
	}
	h := NewDisaggProfileHandler(defaultDecodeProfile, DefaultPrefillProfile, "", nil, nil).
		WithStageOrder(StageOrderPrefillFirst)
	results := map[string]*scheduling.ProfileRunResult{
		DefaultPrefillProfile: nil,
		defaultDecodeProfile:  makeProfileRunResult("pod1"),
	}

	LlmdDisaggDecisionCount.Reset()
	got := h.Pick(ctx, req, profiles, results)
	assert.ElementsMatch(t, []string{}, profileNames(got), "all stages should be done")
	assert.Equal(t, 0, testutil.CollectAndCount(LlmdDisaggDecisionCount),
		"a request rejected for no prefill endpoint must not be counted as a routing decision")

	_, err := h.ProcessResults(ctx, req, results)
	assert.Error(t, err)
}

// The sidecar runs P/D only on the generation API paths and forwards every
// other request to its decoder, so a request on another path must complete
// decode-only, without a prefill pod, in both stage orders.
func TestHandler_PD_PathWithoutPDRoute(t *testing.T) {
	ctx := utils.NewTestContext(t)
	profiles := map[string]scheduling.SchedulerProfile{
		defaultDecodeProfile:  &mockProfile{},
		DefaultPrefillProfile: &mockProfile{},
	}
	newRequest := func(path string) *scheduling.InferenceRequest {
		req := completionsRequest(testLongPrompt)
		req.Headers = map[string]string{}
		if path != "" {
			req.Headers[":path"] = path
		}
		return req
	}
	decodeOnlyCount := func() float64 {
		return testutil.ToFloat64(LlmdDisaggDecisionCount.WithLabelValues(
			"", DisaggProfileHandlerType, "unknown", metricsutil.DisaggPathDecodeOnly))
	}

	tests := []struct {
		path        string
		wantPrefill bool
	}{
		{path: reqcommon.PathEmbeddings},
		{path: reqcommon.PathImagesGenerations},
		{path: reqcommon.PathImagesEdits},
		{path: reqcommon.PathAudioSpeech},
		{path: reqcommon.PathAudioGenerate},
		{path: reqcommon.PathVideos},
		{path: reqcommon.PathConversations},
		{path: reqcommon.PathMessages + "/count_tokens"},
		{path: reqcommon.PathChatCompletions + "/render"},
		{path: reqcommon.PathChatCompletions, wantPrefill: true},
		{path: reqcommon.PathChatCompletions + "/", wantPrefill: true},
		{path: reqcommon.PathCompletions, wantPrefill: true},
		{path: reqcommon.PathResponses, wantPrefill: true},
		{path: reqcommon.PathMessages, wantPrefill: true},
		{path: reqcommon.PathVLLMGenerate, wantPrefill: true},
		{path: reqcommon.PathSGLangGenerate, wantPrefill: true},
		{path: vllmpb.Inference_Generate_FullMethodName, wantPrefill: true},
		{path: vllmpb.Inference_GenerateStream_FullMethodName, wantPrefill: true},
		{path: sglangapiv1.SglangService_Generate_FullMethodName, wantPrefill: true},
		{path: sglangapiv1.SglangService_HealthCheck_FullMethodName},
		// GetRequestPath reads a request without a path as /v1/completions.
		{path: "", wantPrefill: true},
	}

	for _, tt := range tests {
		t.Run("decode-first "+tt.path, func(t *testing.T) {
			req := newRequest(tt.path)
			h := NewDisaggProfileHandler(defaultDecodeProfile, DefaultPrefillProfile, "",
				newAlwaysDisaggPDDecider(), nil)
			results := map[string]*scheduling.ProfileRunResult{
				defaultDecodeProfile: makeProfileRunResult("pod1"),
			}

			LlmdDisaggDecisionCount.Reset()
			got := h.Pick(ctx, req, profiles, results)
			if tt.wantPrefill {
				assert.ElementsMatch(t, []string{DefaultPrefillProfile}, profileNames(got))
				return
			}
			assert.ElementsMatch(t, []string{}, profileNames(got), "prefill must not run")
			assert.InDelta(t, 1, decodeOnlyCount(), 0)

			res, err := h.ProcessResults(ctx, req, results)
			require.NoError(t, err, "a request without a P/D route must not need a prefill pod")
			assert.Contains(t, res.ProfileResults, defaultDecodeProfile)
			assert.NotContains(t, res.ProfileResults, DefaultPrefillProfile)
		})

		t.Run("prefill-first "+tt.path, func(t *testing.T) {
			req := newRequest(tt.path)
			h := NewDisaggProfileHandler(defaultDecodeProfile, DefaultPrefillProfile, "", nil, nil).
				WithStageOrder(StageOrderPrefillFirst)
			results := map[string]*scheduling.ProfileRunResult{}

			got := h.Pick(ctx, req, profiles, results)
			if tt.wantPrefill {
				assert.ElementsMatch(t, []string{DefaultPrefillProfile}, profileNames(got))
				return
			}
			assert.ElementsMatch(t, []string{defaultDecodeProfile}, profileNames(got), "prefill must not run")

			results[defaultDecodeProfile] = makeProfileRunResult("pod1")
			LlmdDisaggDecisionCount.Reset()
			got = h.Pick(ctx, req, profiles, results)
			assert.ElementsMatch(t, []string{}, profileNames(got))
			assert.InDelta(t, 1, decodeOnlyCount(), 0)

			res, err := h.ProcessResults(ctx, req, results)
			require.NoError(t, err, "a request without a P/D route must not need a prefill pod")
			assert.NotContains(t, res.ProfileResults, DefaultPrefillProfile)
		})
	}
}

func TestHandler_DecodeOnlyPromptLists(t *testing.T) {
	ctx := t.Context()
	profiles := map[string]scheduling.SchedulerProfile{
		defaultDecodeProfile:  &mockProfile{},
		DefaultPrefillProfile: &mockProfile{},
	}
	const enabled = `"decodeOnlyPromptLists":true`
	tests := []struct {
		name        string
		option      string
		path        string
		parsedPath  string
		prompt      string
		wantPrefill bool
	}{
		{name: "string_list", option: enabled, path: reqcommon.PathCompletions, prompt: `["a","b"]`},
		{name: "token_id_lists", option: enabled, path: reqcommon.PathCompletions, prompt: `[[1,2],[3]]`},
		{name: "envelope_path", option: enabled, path: "/envelope", parsedPath: reqcommon.PathCompletions, prompt: `["a","b"]`},
		{name: "one_string", option: enabled, path: reqcommon.PathCompletions, prompt: `"a"`, wantPrefill: true},
		{name: "list_of_one", option: enabled, path: reqcommon.PathCompletions, prompt: `["a"]`, wantPrefill: true},
		{name: "flat_token_ids", option: enabled, path: reqcommon.PathCompletions, prompt: `[1,2]`, wantPrefill: true},
		{name: "other_route", option: enabled, path: reqcommon.PathChatCompletions, prompt: `["a","b"]`, wantPrefill: true},
		{name: "default", path: reqcommon.PathCompletions, prompt: `["a","b"]`, wantPrefill: true},
	}
	orders := []struct {
		name   string
		params string
	}{
		{name: "decode_first", params: `"deciders":{"prefill":"` + AlwaysDisaggPDDeciderPluginType + `"}`},
		{name: "prefill_first", params: `"stageOrder":"prefill-first"`},
	}
	for _, tt := range tests {
		for _, order := range orders {
			t.Run(tt.name+"_"+order.name, func(t *testing.T) {
				handle := handleWithDeciders(ctx)
				params := order.params
				if tt.option != "" {
					params += "," + tt.option
				}
				p, err := HandlerFactory("handler", json.NewDecoder(strings.NewReader("{"+params+"}")), handle)
				require.NoError(t, err)
				h := p.(*Handler)

				req := completionsRequest(testLongPrompt)
				req.Headers = map[string]string{":path": tt.path}
				req.Body.ParsedPath = tt.parsedPath
				req.Body.Payload = fwkrequest.PayloadMap{reqcommon.FieldPrompt: json.RawMessage(tt.prompt)}

				results := map[string]*scheduling.ProfileRunResult{}
				for picked := h.Pick(ctx, req, profiles, results); len(picked) > 0; picked = h.Pick(ctx, req, profiles, results) {
					for name := range picked {
						results[name] = makeProfileRunResult(name + "-pod")
					}
				}
				res, err := h.ProcessResults(ctx, req, results)
				require.NoError(t, err)
				assert.Contains(t, res.ProfileResults, defaultDecodeProfile)
				assert.Equal(t, tt.wantPrefill, res.ProfileResults[DefaultPrefillProfile] != nil)
				assert.Equal(t, !tt.wantPrefill, res.PrefillDeclined)
			})
		}
	}
}

// The decode endpoint computes the prompts of a list that skips prefill, so
// inflight-load-producer has to count them there.
func TestHandler_DecodeOnlyPromptLists_InFlightLoad(t *testing.T) {
	ctx := t.Context()
	profiles := map[string]scheduling.SchedulerProfile{
		defaultDecodeProfile:  &mockProfile{},
		DefaultPrefillProfile: &mockProfile{},
	}
	for name, params := range map[string]string{
		"decode_first":  `{"decodeOnlyPromptLists":true,"deciders":{"prefill":"` + AlwaysDisaggPDDeciderPluginType + `"}}`,
		"prefill_first": `{"decodeOnlyPromptLists":true,"stageOrder":"prefill-first"}`,
	} {
		t.Run(name, func(t *testing.T) {
			handle := handleWithDeciders(ctx)
			p, err := HandlerFactory("handler", json.NewDecoder(strings.NewReader(params)), handle)
			require.NoError(t, err)
			h := p.(*Handler)
			p, err = inflightload.InFlightLoadProducerFactory("load", json.NewDecoder(strings.NewReader(
				`{"addEstimatedOutputTokens":true,"maxEstimatedOutputTokens":0}`)), handle)
			require.NoError(t, err)
			load := p.(*inflightload.InFlightLoadProducer)

			req := completionsRequest("")
			req.RequestID = "prompt-list"
			req.Headers = map[string]string{":path": reqcommon.PathCompletions}
			req.Body.Payload = fwkrequest.PayloadMap{reqcommon.FieldPrompt: json.RawMessage(`[[1,2,3],[4,5]]`)}
			req.Body.TokenizedRequest.Prompts = []fwkrequest.PromptTokens{{TokenIDs: []uint32{1, 2, 3}}, {TokenIDs: []uint32{4, 5}}}

			endpoints := map[string]scheduling.Endpoint{}
			for profile, role := range map[string]string{defaultDecodeProfile: bylabel.RoleDecode, DefaultPrefillProfile: bylabel.RolePrefill} {
				endpoints[profile] = kvEndpoint(profile, role, "", nil)
			}
			results := map[string]*scheduling.ProfileRunResult{}
			for picked := h.Pick(ctx, req, profiles, results); len(picked) > 0; picked = h.Pick(ctx, req, profiles, results) {
				for profile := range picked {
					results[profile] = &scheduling.ProfileRunResult{TargetEndpoints: []scheduling.Endpoint{endpoints[profile]}}
				}
			}
			res, err := h.ProcessResults(ctx, req, results)
			require.NoError(t, err)
			require.NoError(t, load.PreRequest(ctx, req, res))

			decode := endpoints[defaultDecodeProfile].GetMetadata().ID.String()
			prefill := endpoints[DefaultPrefillProfile].GetMetadata().ID.String()
			assert.Equal(t, int64(5), load.GetTokens(decode))
			assert.Zero(t, load.GetTokens(prefill))
			assert.Zero(t, load.GetRequests(prefill))
		})
	}
}

func TestHandler_ProcessResults_NilRequest(t *testing.T) {
	h := NewDisaggProfileHandler(defaultDecodeProfile, DefaultPrefillProfile, "",
		nil, nil)
	results := map[string]*scheduling.ProfileRunResult{
		defaultDecodeProfile: makeProfileRunResult("pod1"),
	}
	_, err := h.ProcessResults(context.Background(), nil, results)
	assert.Error(t, err)
	assert.Contains(t, err.Error(), "request is nil")
}

// ── Custom profile name tests ─────────────────────────────────────────────────

func TestHandler_Pick_CustomProfiles(t *testing.T) {
	ctx := utils.NewTestContext(t)

	profiles := map[string]scheduling.SchedulerProfile{
		customDecodeProfile:  &mockProfile{},
		customPrefillProfile: &mockProfile{},
		customEncodeProfile:  &mockProfile{},
	}

	decider, err := NewPrefixBasedPDDecider(PrefixBasedPDDeciderConfig{NonCachedTokens: 1})
	assert.NoError(t, err)

	h := NewDisaggProfileHandler(
		customDecodeProfile, customPrefillProfile, customEncodeProfile,
		decider, NewAlwaysDisaggEncodeDecider(),
	)

	// Stage 1: decode not run → run decode
	got := h.Pick(ctx, chatRequest(true, false, false), profiles, map[string]*scheduling.ProfileRunResult{})
	assert.ElementsMatch(t, []string{customDecodeProfile}, profileNames(got))

	// Stage 2: decode done, multimodal → run encode
	results := map[string]*scheduling.ProfileRunResult{
		customDecodeProfile: makeProfileRunResult("pod1"),
	}
	got = h.Pick(ctx, chatRequest(true, false, false), profiles, results)
	assert.ElementsMatch(t, []string{customEncodeProfile}, profileNames(got))
}

func TestHandler_ProcessResults_CustomProfiles(t *testing.T) {
	h := NewDisaggProfileHandler(
		customDecodeProfile, customPrefillProfile, customEncodeProfile,
		nil, nil,
	)

	results := map[string]*scheduling.ProfileRunResult{
		customDecodeProfile:  makeProfileRunResult("pod1"),
		customPrefillProfile: makeProfileRunResult("pod2"),
		customEncodeProfile:  makeProfileRunResult("pod3"),
	}

	req := &scheduling.InferenceRequest{Headers: map[string]string{}}
	res, err := h.ProcessResults(context.Background(), req, results)
	assert.NoError(t, err)
	assert.Equal(t, customDecodeProfile, res.PrimaryProfileName)
	assert.Contains(t, res.ProfileResults, customDecodeProfile)
	assert.Contains(t, res.ProfileResults, customPrefillProfile)
	assert.Contains(t, res.ProfileResults, customEncodeProfile)
}

// ── E/PD Pick tests ──────────────────────────────────────────────────────────

func TestHandler_Pick_EPD(t *testing.T) {
	ctx := utils.NewTestContext(t)

	profiles := map[string]scheduling.SchedulerProfile{
		defaultDecodeProfile: &mockProfile{},
		defaultEncodeProfile: &mockProfile{},
	}

	tests := []struct {
		name    string
		req     *scheduling.InferenceRequest
		results map[string]*scheduling.ProfileRunResult
		want    []string
	}{
		{
			name:    "decode not run → run decode",
			req:     chatRequest(true, false, false),
			results: map[string]*scheduling.ProfileRunResult{},
			want:    []string{defaultDecodeProfile},
		},
		{
			name:    "decode failed → done",
			req:     chatRequest(true, false, false),
			results: map[string]*scheduling.ProfileRunResult{defaultDecodeProfile: nil},
			want:    []string{},
		},
		{
			name: "no multimodal → skip encode",
			req:  chatRequest(false, false, false),
			results: map[string]*scheduling.ProfileRunResult{
				defaultDecodeProfile: makeProfileRunResult("pod1"),
			},
			want: []string{},
		},
		{
			name: "image → run encode",
			req:  chatRequest(true, false, false),
			results: map[string]*scheduling.ProfileRunResult{
				defaultDecodeProfile: makeProfileRunResult("pod1"),
			},
			want: []string{defaultEncodeProfile},
		},
		{
			name: "video → run encode",
			req:  chatRequest(false, true, false),
			results: map[string]*scheduling.ProfileRunResult{
				defaultDecodeProfile: makeProfileRunResult("pod1"),
			},
			want: []string{defaultEncodeProfile},
		},
		{
			name: "audio → run encode",
			req:  chatRequest(false, false, true),
			results: map[string]*scheduling.ProfileRunResult{
				defaultDecodeProfile: makeProfileRunResult("pod1"),
			},
			want: []string{defaultEncodeProfile},
		},
		{
			name: "encode failed → done",
			req:  chatRequest(true, false, false),
			results: map[string]*scheduling.ProfileRunResult{
				defaultDecodeProfile: makeProfileRunResult("pod1"),
				defaultEncodeProfile: nil,
			},
			want: []string{},
		},
		{
			name: "all profiles done → done",
			req:  chatRequest(true, false, false),
			results: map[string]*scheduling.ProfileRunResult{
				defaultDecodeProfile: makeProfileRunResult("pod1"),
				defaultEncodeProfile: makeProfileRunResult("pod2"),
			},
			want: []string{},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			h := NewDisaggProfileHandler(defaultDecodeProfile, "", defaultEncodeProfile, nil, NewAlwaysDisaggEncodeDecider())
			got := h.Pick(ctx, tt.req, profiles, tt.results)
			assert.ElementsMatch(t, tt.want, profileNames(got))
		})
	}
}

func TestHandler_Pick_EPD_EncodeDecider(t *testing.T) {
	ctx := utils.NewTestContext(t)

	profiles := map[string]scheduling.SchedulerProfile{
		defaultDecodeProfile: &mockProfile{},
		defaultEncodeProfile: &mockProfile{},
	}
	results := map[string]*scheduling.ProfileRunResult{
		defaultDecodeProfile: makeProfileRunResult("pod1"),
	}

	tests := []struct {
		name  string
		allow bool
		want  []string
	}{
		{"decider approves → run encode", true, []string{defaultEncodeProfile}},
		{"decider rejects → skip encode", false, nil},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			h := NewDisaggProfileHandler(defaultDecodeProfile, "", defaultEncodeProfile,
				nil, &mockEncodeDecider{allow: tt.allow})
			got := h.Pick(ctx, chatRequest(true, false, false), profiles, results)
			assert.ElementsMatch(t, tt.want, profileNames(got))
		})
	}
}

// ── E/PD ProcessResults tests ────────────────────────────────────────────────

func TestHandler_ProcessResults_EPD(t *testing.T) {
	tests := []struct {
		name      string
		results   map[string]*scheduling.ProfileRunResult
		expectErr bool
		check     func(*testing.T, *scheduling.SchedulingResult)
	}{
		{
			name:      "decode failed → error",
			results:   map[string]*scheduling.ProfileRunResult{defaultDecodeProfile: nil},
			expectErr: true,
		},
		{
			name: "decode only",
			results: map[string]*scheduling.ProfileRunResult{
				defaultDecodeProfile: makeProfileRunResult("pod1"),
			},
			check: func(t *testing.T, res *scheduling.SchedulingResult) {
				assert.Contains(t, res.ProfileResults, defaultDecodeProfile)
				assert.NotContains(t, res.ProfileResults, defaultEncodeProfile)
			},
		},
		{
			name: "decode + encode",
			results: map[string]*scheduling.ProfileRunResult{
				defaultDecodeProfile: makeProfileRunResult("pod1"),
				defaultEncodeProfile: makeProfileRunResult("pod2"),
			},
			check: func(t *testing.T, res *scheduling.SchedulingResult) {
				assert.Contains(t, res.ProfileResults, defaultDecodeProfile)
				assert.Contains(t, res.ProfileResults, defaultEncodeProfile)
			},
		},
		{
			name: "encode nil (rejected) → omitted",
			results: map[string]*scheduling.ProfileRunResult{
				defaultDecodeProfile: makeProfileRunResult("pod1"),
				defaultEncodeProfile: nil,
			},
			check: func(t *testing.T, res *scheduling.SchedulingResult) {
				assert.Contains(t, res.ProfileResults, defaultDecodeProfile)
				assert.NotContains(t, res.ProfileResults, defaultEncodeProfile)
			},
		},
		{
			name: "encode ran but returned 0 endpoints - included in results",
			results: map[string]*scheduling.ProfileRunResult{
				defaultDecodeProfile: makeProfileRunResult("pod1"),
				defaultEncodeProfile: {TargetEndpoints: []scheduling.Endpoint{}},
			},
			check: func(t *testing.T, res *scheduling.SchedulingResult) {
				assert.Contains(t, res.ProfileResults, defaultDecodeProfile)
				assert.Contains(t, res.ProfileResults, defaultEncodeProfile)
				assert.Empty(t, res.ProfileResults[defaultEncodeProfile].TargetEndpoints)
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			h := NewDisaggProfileHandler(defaultDecodeProfile, "", defaultEncodeProfile, nil, NewAlwaysDisaggEncodeDecider())
			res, err := h.ProcessResults(context.Background(), &scheduling.InferenceRequest{}, tt.results)
			if tt.expectErr {
				assert.Error(t, err)
				return
			}
			assert.NoError(t, err)
			assert.Equal(t, defaultDecodeProfile, res.PrimaryProfileName)
			tt.check(t, res)
		})
	}
}

// ── E/P/D Pick tests ─────────────────────────────────────────────────────────

func TestHandler_Pick_EPD_Full(t *testing.T) {
	ctx := utils.NewTestContext(t)

	profiles := map[string]scheduling.SchedulerProfile{
		defaultDecodeProfile:  &mockProfile{},
		DefaultPrefillProfile: &mockProfile{},
		defaultEncodeProfile:  &mockProfile{},
	}

	multimodalLong := withPrompt(chatRequest(true, false, false), testLongPrompt)

	tests := []struct {
		name            string
		req             *scheduling.InferenceRequest
		nonCachedTokens int
		cachedTokens    int
		results         map[string]*scheduling.ProfileRunResult
		want            []string
	}{
		{
			name:            "decode not run → run decode",
			req:             multimodalLong,
			nonCachedTokens: 1,
			results:         map[string]*scheduling.ProfileRunResult{},
			want:            []string{defaultDecodeProfile},
		},
		{
			name:            "decode failed → done",
			req:             multimodalLong,
			nonCachedTokens: 1,
			results:         map[string]*scheduling.ProfileRunResult{defaultDecodeProfile: nil},
			want:            []string{},
		},
		{
			name:            "multimodal_high_uncached_tokens_runs_prefill_before_encode",
			req:             multimodalLong,
			nonCachedTokens: 1,
			results: map[string]*scheduling.ProfileRunResult{
				defaultDecodeProfile: makeProfileRunResult("pod1"),
			},
			want: []string{DefaultPrefillProfile},
		},
		{
			name:            "text-only, high uncached tokens → skip encode, run prefill",
			req:             completionsRequest(testLongPrompt),
			nonCachedTokens: 1, cachedTokens: 0,
			results: map[string]*scheduling.ProfileRunResult{
				defaultDecodeProfile: makeProfileRunResult("pod1"),
			},
			want: []string{DefaultPrefillProfile},
		},
		{
			name:            "text-only, prefill not needed → done",
			req:             completionsRequest(testLongPrompt),
			nonCachedTokens: 100,
			results: map[string]*scheduling.ProfileRunResult{
				defaultDecodeProfile: makeProfileRunResult("pod1"),
			},
			want: []string{},
		},
		{
			name:            "multimodal_short_prompt_skips_prefill",
			req:             withPrompt(chatRequest(true, false, false), "hello world"),
			nonCachedTokens: 4,
			results: map[string]*scheduling.ProfileRunResult{
				defaultDecodeProfile: makeProfileRunResult("pod1"),
			},
			want: []string{defaultEncodeProfile},
		},
		{
			name:            "prefill_done_runs_encode",
			req:             multimodalLong,
			nonCachedTokens: 1, cachedTokens: 0,
			results: map[string]*scheduling.ProfileRunResult{
				defaultDecodeProfile:  makeProfileRunResult("pod1"),
				DefaultPrefillProfile: makeProfileRunResult("pod2"),
			},
			want: []string{defaultEncodeProfile},
		},
		{
			name:            "encode_failed_is_done",
			req:             multimodalLong,
			nonCachedTokens: 1, cachedTokens: 0,
			results: map[string]*scheduling.ProfileRunResult{
				defaultDecodeProfile:  makeProfileRunResult("pod1"),
				DefaultPrefillProfile: makeProfileRunResult("pod2"),
				defaultEncodeProfile:  nil,
			},
			want: []string{},
		},
		{
			name:            "all three done → done",
			req:             multimodalLong,
			nonCachedTokens: 1,
			results: map[string]*scheduling.ProfileRunResult{
				defaultDecodeProfile:  makeProfileRunResult("pod1"),
				defaultEncodeProfile:  makeProfileRunResult("pod2"),
				DefaultPrefillProfile: makeProfileRunResult("pod3"),
			},
			want: []string{},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			decider, err := NewPrefixBasedPDDecider(PrefixBasedPDDeciderConfig{NonCachedTokens: tt.nonCachedTokens})
			assert.NoError(t, err)

			h := NewDisaggProfileHandler(
				defaultDecodeProfile, DefaultPrefillProfile, defaultEncodeProfile,
				decider, NewAlwaysDisaggEncodeDecider(),
			)

			inputTokens := 0
			if tt.req.Body.Completions != nil {
				inputTokens = len(tt.req.Body.Completions.Prompt.Raw) / averageCharactersPerToken
			} else if tt.req.Body.ChatCompletions != nil {
				b, _ := json.Marshal(tt.req.Body.ChatCompletions.Messages())
				inputTokens = len(b) / averageCharactersPerToken
			}
			injectPrefixCache(tt.results, tt.cachedTokens, inputTokens)

			got := h.Pick(ctx, tt.req, profiles, tt.results)
			assert.ElementsMatch(t, tt.want, profileNames(got))
		})
	}
}

func TestHandler_Pick_EPD_Full_EncodeDecider(t *testing.T) {
	ctx := utils.NewTestContext(t)

	multimodalLong := withPrompt(chatRequest(true, false, false), testLongPrompt)

	profiles := map[string]scheduling.SchedulerProfile{
		defaultDecodeProfile:  &mockProfile{},
		DefaultPrefillProfile: &mockProfile{},
		defaultEncodeProfile:  &mockProfile{},
	}

	tests := []struct {
		name     string
		allow    bool
		wantNext []string // expected next profile from Pick (encode not yet run)
	}{
		{"decider_approves_runs_encode", true, []string{defaultEncodeProfile}},
		{"decider_rejects_skips_encode", false, []string{}},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			decider, err := NewPrefixBasedPDDecider(PrefixBasedPDDeciderConfig{NonCachedTokens: 1})
			assert.NoError(t, err)

			h := NewDisaggProfileHandler(
				defaultDecodeProfile, DefaultPrefillProfile, defaultEncodeProfile,
				decider, &mockEncodeDecider{allow: tt.allow},
			)

			results := map[string]*scheduling.ProfileRunResult{
				defaultDecodeProfile:  makeProfileRunResult("pod1"),
				DefaultPrefillProfile: makeProfileRunResult("pod2"),
			}

			inputTokens := len(testLongPrompt) / averageCharactersPerToken
			injectPrefixCache(results, 0, inputTokens)

			got := h.Pick(ctx, multimodalLong, profiles, results)
			assert.ElementsMatch(t, tt.wantNext, profileNames(got))
		})
	}
}

// ── E/P/D ProcessResults tests ───────────────────────────────────────────────

func TestHandler_ProcessResults_EPD_Full(t *testing.T) {
	tests := []struct {
		name      string
		results   map[string]*scheduling.ProfileRunResult
		expectErr bool
		check     func(*testing.T, *scheduling.SchedulingResult)
	}{
		{
			name:      "decode failed → error",
			results:   map[string]*scheduling.ProfileRunResult{defaultDecodeProfile: nil},
			expectErr: true,
		},
		{
			name: "decode only",
			results: map[string]*scheduling.ProfileRunResult{
				defaultDecodeProfile: makeProfileRunResult("pod1"),
			},
			check: func(t *testing.T, res *scheduling.SchedulingResult) {
				assert.Contains(t, res.ProfileResults, defaultDecodeProfile)
				assert.NotContains(t, res.ProfileResults, defaultEncodeProfile)
				assert.NotContains(t, res.ProfileResults, DefaultPrefillProfile)
			},
		},
		{
			name: "all three stages",
			results: map[string]*scheduling.ProfileRunResult{
				defaultDecodeProfile:  makeProfileRunResult("pod1"),
				defaultEncodeProfile:  makeProfileRunResult("pod2"),
				DefaultPrefillProfile: makeProfileRunResult("pod3"),
			},
			check: func(t *testing.T, res *scheduling.SchedulingResult) {
				assert.Contains(t, res.ProfileResults, defaultDecodeProfile)
				assert.Contains(t, res.ProfileResults, defaultEncodeProfile)
				assert.Contains(t, res.ProfileResults, DefaultPrefillProfile)
			},
		},
		{
			name: "encode nil → omitted",
			results: map[string]*scheduling.ProfileRunResult{
				defaultDecodeProfile:  makeProfileRunResult("pod1"),
				defaultEncodeProfile:  nil,
				DefaultPrefillProfile: makeProfileRunResult("pod3"),
			},
			check: func(t *testing.T, res *scheduling.SchedulingResult) {
				assert.Contains(t, res.ProfileResults, defaultDecodeProfile)
				assert.NotContains(t, res.ProfileResults, defaultEncodeProfile)
				assert.Contains(t, res.ProfileResults, DefaultPrefillProfile)
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			decider, _ := NewPrefixBasedPDDecider(PrefixBasedPDDeciderConfig{})
			h := NewDisaggProfileHandler(
				defaultDecodeProfile, DefaultPrefillProfile, defaultEncodeProfile,
				decider, NewAlwaysDisaggEncodeDecider(),
			)
			res, err := h.ProcessResults(context.Background(), &scheduling.InferenceRequest{}, tt.results)
			if tt.expectErr {
				assert.Error(t, err)
				return
			}
			assert.NoError(t, err)
			assert.Equal(t, defaultDecodeProfile, res.PrimaryProfileName)
			tt.check(t, res)
		})
	}
}

// ── Nil decider tests ────────────────────────────────────────────────────────

func TestHandler_Pick_NilDeciders(t *testing.T) {
	ctx := utils.NewTestContext(t)

	profiles := map[string]scheduling.SchedulerProfile{
		defaultDecodeProfile:  &mockProfile{},
		DefaultPrefillProfile: &mockProfile{},
		defaultEncodeProfile:  &mockProfile{},
	}

	multimodalLong := withPrompt(chatRequest(true, false, false), testLongPrompt)

	tests := []struct {
		name          string
		pdDecider     deciderPlugin
		encodeDecider deciderPlugin
		req           *scheduling.InferenceRequest
		results       map[string]*scheduling.ProfileRunResult
		want          []string
		description   string
	}{
		{
			name:          "both deciders nil, decode not run → run decode",
			pdDecider:     nil,
			encodeDecider: nil,
			req:           multimodalLong,
			results:       map[string]*scheduling.ProfileRunResult{},
			want:          []string{defaultDecodeProfile},
			description:   "Should run decode first regardless of nil deciders",
		},
		{
			name:          "both deciders nil, decode done → skip both encode and prefill",
			pdDecider:     nil,
			encodeDecider: nil,
			req:           multimodalLong,
			results: map[string]*scheduling.ProfileRunResult{
				defaultDecodeProfile: makeProfileRunResult("pod1"),
			},
			want:        []string{},
			description: "With nil deciders, both encode and prefill should be skipped",
		},
		{
			name:          "pdDecider nil, encodeDecider present, multimodal → run encode",
			pdDecider:     nil,
			encodeDecider: NewAlwaysDisaggEncodeDecider(),
			req:           multimodalLong,
			results: map[string]*scheduling.ProfileRunResult{
				defaultDecodeProfile: makeProfileRunResult("pod1"),
			},
			want:        []string{defaultEncodeProfile},
			description: "Nil pdDecider should not affect encode stage",
		},
		{
			name:          "pdDecider nil, encodeDecider present, encode done → skip prefill",
			pdDecider:     nil,
			encodeDecider: NewAlwaysDisaggEncodeDecider(),
			req:           multimodalLong,
			results: map[string]*scheduling.ProfileRunResult{
				defaultDecodeProfile: makeProfileRunResult("pod1"),
				defaultEncodeProfile: makeProfileRunResult("pod2"),
			},
			want:        []string{},
			description: "Nil pdDecider should cause prefill to be skipped",
		},
		{
			name:          "encodeDecider nil, pdDecider present, text-only → run prefill",
			pdDecider:     newAlwaysDisaggPDDecider(),
			encodeDecider: nil,
			req:           completionsRequest(testLongPrompt),
			results: map[string]*scheduling.ProfileRunResult{
				defaultDecodeProfile: makeProfileRunResult("pod1"),
			},
			want:        []string{DefaultPrefillProfile},
			description: "Nil encodeDecider should not affect prefill stage for text-only",
		},
		{
			name:          "encodeDecider nil, pdDecider present, multimodal → skip encode, run prefill",
			pdDecider:     newAlwaysDisaggPDDecider(),
			encodeDecider: nil,
			req:           multimodalLong,
			results: map[string]*scheduling.ProfileRunResult{
				defaultDecodeProfile: makeProfileRunResult("pod1"),
			},
			want:        []string{DefaultPrefillProfile},
			description: "Nil encodeDecider should skip encode even for multimodal, then run prefill",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			h := NewDisaggProfileHandler(
				defaultDecodeProfile, DefaultPrefillProfile, defaultEncodeProfile,
				tt.pdDecider, tt.encodeDecider,
			)

			// Inject prefix cache if needed for PD decider
			if tt.req.Body.Completions != nil {
				inputTokens := len(tt.req.Body.Completions.Prompt.Raw) / averageCharactersPerToken
				injectPrefixCache(tt.results, 0, inputTokens)
			}

			got := h.Pick(ctx, tt.req, profiles, tt.results)
			assert.ElementsMatch(t, tt.want, profileNames(got), tt.description)
		})
	}
}

func TestHandler_ProcessResults_NilDeciders(t *testing.T) {
	tests := []struct {
		name          string
		pdDecider     deciderPlugin
		encodeDecider deciderPlugin
		results       map[string]*scheduling.ProfileRunResult
		expectErr     bool
		check         func(*testing.T, *scheduling.SchedulingResult)
		description   string
	}{
		{
			name:          "both deciders nil, decode only",
			pdDecider:     nil,
			encodeDecider: nil,
			results: map[string]*scheduling.ProfileRunResult{
				defaultDecodeProfile: makeProfileRunResult("pod1"),
			},
			check: func(t *testing.T, res *scheduling.SchedulingResult) {
				assert.Contains(t, res.ProfileResults, defaultDecodeProfile)
				assert.NotContains(t, res.ProfileResults, defaultEncodeProfile)
				assert.NotContains(t, res.ProfileResults, DefaultPrefillProfile)
			},
			description: "Should only include decode profile when both deciders are nil",
		},
		{
			name:          "pdDecider nil, encode ran successfully",
			pdDecider:     nil,
			encodeDecider: NewAlwaysDisaggEncodeDecider(),
			results: map[string]*scheduling.ProfileRunResult{
				defaultDecodeProfile: makeProfileRunResult("pod1"),
				defaultEncodeProfile: makeProfileRunResult("pod2"),
			},
			check: func(t *testing.T, res *scheduling.SchedulingResult) {
				assert.Contains(t, res.ProfileResults, defaultDecodeProfile)
				assert.Contains(t, res.ProfileResults, defaultEncodeProfile)
				assert.NotContains(t, res.ProfileResults, DefaultPrefillProfile)
			},
			description: "Should include decode and encode, but not prefill when pdDecider is nil",
		},
		{
			name:          "encodeDecider nil, prefill ran successfully",
			pdDecider:     newAlwaysDisaggPDDecider(),
			encodeDecider: nil,
			results: map[string]*scheduling.ProfileRunResult{
				defaultDecodeProfile:  makeProfileRunResult("pod1"),
				DefaultPrefillProfile: makeProfileRunResult("pod3"),
			},
			check: func(t *testing.T, res *scheduling.SchedulingResult) {
				assert.Contains(t, res.ProfileResults, defaultDecodeProfile)
				assert.NotContains(t, res.ProfileResults, defaultEncodeProfile)
				assert.Contains(t, res.ProfileResults, DefaultPrefillProfile)
			},
			description: "Should include decode and prefill, but not encode when encodeDecider is nil",
		},
		{
			name:          "both deciders nil, decode failed → error",
			pdDecider:     nil,
			encodeDecider: nil,
			results: map[string]*scheduling.ProfileRunResult{
				defaultDecodeProfile: nil,
			},
			expectErr:   true,
			description: "Should error when decode fails, regardless of nil deciders",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			h := NewDisaggProfileHandler(
				defaultDecodeProfile, DefaultPrefillProfile, defaultEncodeProfile,
				tt.pdDecider, tt.encodeDecider,
			)

			res, err := h.ProcessResults(context.Background(), &scheduling.InferenceRequest{}, tt.results)
			if tt.expectErr {
				assert.Error(t, err, tt.description)
				return
			}
			assert.NoError(t, err, tt.description)
			assert.Equal(t, defaultDecodeProfile, res.PrimaryProfileName)
			if tt.check != nil {
				tt.check(t, res)
			}
		})
	}
}

func TestHandler_Factory_NilDeciders(t *testing.T) {
	ctx := utils.NewTestContext(t)
	handle := handleWithDeciders(ctx)

	tests := []struct {
		name        string
		params      map[string]any
		expectErr   bool
		description string
	}{
		{
			name: "DefaultPrefillProfile set, no pdDecider → valid (decider optional)",
			params: map[string]any{
				"profiles": map[string]any{"prefill": "prefill"},
			},
			expectErr:   false,
			description: "Should allow profiles.prefill without deciders.prefill",
		},
		{
			name: "encodeProfile set, no encodeDecider → valid (decider optional)",
			params: map[string]any{
				"profiles": map[string]any{"encode": "encode"},
			},
			expectErr:   false,
			description: "Should allow profiles.encode without deciders.encode",
		},
		{
			name: "both profiles set, no deciders → valid",
			params: map[string]any{
				"profiles": map[string]any{"prefill": "prefill", "encode": "encode"},
			},
			expectErr:   false,
			description: "Should allow both profiles without any deciders",
		},
		{
			name:        "no profiles, no deciders → valid (decode-only)",
			params:      map[string]any{},
			expectErr:   false,
			description: "Should allow decode-only configuration",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			b, _ := json.Marshal(tt.params)
			p, err := HandlerFactory("h", plugin.StrictDecoder(b), handle)
			if tt.expectErr {
				assert.Error(t, err, tt.description)
				assert.Nil(t, p)
			} else {
				assert.NoError(t, err, tt.description)
				assert.NotNil(t, p)
			}
		})
	}
}

func TestHandler_PreRequest_EncodeMultipleEndpoints(t *testing.T) {
	ctx := utils.NewTestContext(t)
	h := NewDisaggProfileHandler("decode", "", "encode", nil, nil)

	eps := []scheduling.Endpoint{
		scheduling.NewEndpoint(&fwkdl.EndpointMetadata{Address: "10.0.0.1", Port: "8000"}, nil, nil),
		scheduling.NewEndpoint(&fwkdl.EndpointMetadata{Address: "10.0.0.2", Port: "8000"}, nil, nil),
	}
	request := &scheduling.InferenceRequest{Headers: map[string]string{}}
	result := &scheduling.SchedulingResult{
		PrimaryProfileName: "decode",
		ProfileResults: map[string]*scheduling.ProfileRunResult{
			"encode": {TargetEndpoints: eps},
		},
	}

	_ = h.PreRequest(ctx, request, result)

	want := net.JoinHostPort("10.0.0.1", "8000") + "," + net.JoinHostPort("10.0.0.2", "8000")
	assert.Equal(t, want, request.Headers[routing.EncoderEndpointsHeader])
}

func TestHandler_PreRequest_PrefillDataParallelRank(t *testing.T) {
	ctx := utils.NewTestContext(t)
	h := NewDisaggProfileHandler("decode", "prefill", "", nil, nil)
	resultWith := func(decodeMD, prefillMD *fwkdl.EndpointMetadata) *scheduling.SchedulingResult {
		results := map[string]*scheduling.ProfileRunResult{
			"prefill": {TargetEndpoints: []scheduling.Endpoint{scheduling.NewEndpoint(prefillMD, nil, nil)}},
		}
		if decodeMD != nil {
			results["decode"] = &scheduling.ProfileRunResult{
				TargetEndpoints: []scheduling.Endpoint{scheduling.NewEndpoint(decodeMD, nil, nil)},
			}
		}
		return &scheduling.SchedulingResult{
			PrimaryProfileName: "decode",
			ProfileResults:     results,
		}
	}

	t.Run("rank endpoint sends its rank", func(t *testing.T) {
		request := &scheduling.InferenceRequest{Headers: map[string]string{}}
		_ = h.PreRequest(ctx, request, resultWith(nil, &fwkdl.EndpointMetadata{
			Address: "10.0.0.1", Port: "8000", RankIndex: 1, RankByHeader: true,
		}))
		assert.Equal(t, "10.0.0.1:8000", request.Headers[routing.PrefillEndpointHeader])
		assert.Equal(t, "1", request.Headers[routing.PrefillDataParallelRankHeader])
	})

	t.Run("rank endpoint of a group spanning pods sends its global rank", func(t *testing.T) {
		request := &scheduling.InferenceRequest{Headers: map[string]string{}}
		_ = h.PreRequest(ctx, request, resultWith(nil, &fwkdl.EndpointMetadata{
			Address: "10.0.0.2", Port: "8000", RankIndex: 3, RankByHeader: true,
		}))
		assert.Equal(t, "3", request.Headers[routing.PrefillDataParallelRankHeader])
	})

	t.Run("decode rank endpoint with non-rank prefill sends none", func(t *testing.T) {
		request := &scheduling.InferenceRequest{Headers: map[string]string{}}
		_ = h.PreRequest(ctx, request, resultWith(
			&fwkdl.EndpointMetadata{Address: "10.0.0.3", Port: "8000", RankIndex: 1, RankByHeader: true},
			&fwkdl.EndpointMetadata{Address: "10.0.0.1", Port: "8000"},
		))
		assert.Equal(t, "10.0.0.1:8000", request.Headers[routing.PrefillEndpointHeader])
		assert.Equal(t, routing.NoDataParallelRank, request.Headers[routing.PrefillDataParallelRankHeader])
	})

	t.Run("non-rank decode and prefill endpoints send no rank and drop a client value", func(t *testing.T) {
		request := &scheduling.InferenceRequest{Headers: map[string]string{routing.PrefillDataParallelRankHeader: "3"}}
		_ = h.PreRequest(ctx, request, resultWith(
			&fwkdl.EndpointMetadata{Address: "10.0.0.3", Port: "8000"},
			&fwkdl.EndpointMetadata{Address: "10.0.0.1", Port: "8000"},
		))
		assert.Equal(t, "10.0.0.1:8000", request.Headers[routing.PrefillEndpointHeader])
		assert.NotContains(t, request.Headers, routing.PrefillDataParallelRankHeader)
	})

	t.Run("reportPrefillRank sends multi-port prefill rank including rank 0", func(t *testing.T) {
		parsed, err := DisaggProfileHandlerConfigParser(
			json.NewDecoder(strings.NewReader(`{"reportPrefillRank":true}`)),
			plugin.NewEppHandle(ctx, nil),
		)
		assert.NoError(t, err)
		params, ok := parsed.(DisaggProfileHandlerParameters)
		assert.True(t, ok)
		assert.True(t, params.ReportPrefillRank)

		reportingHandler := NewDisaggProfileHandler("decode", "prefill", "", nil, nil).WithReportPrefillRank(true)
		for _, tc := range []struct {
			port     string
			rank     int
			wantRank string
		}{
			{port: "30010", rank: 0, wantRank: "0"},
			{port: "30011", rank: 1, wantRank: "1"},
		} {
			request := &scheduling.InferenceRequest{Headers: map[string]string{}}
			_ = reportingHandler.PreRequest(ctx, request, resultWith(
				&fwkdl.EndpointMetadata{Address: "10.0.0.3", Port: "30010", RankIndex: 0, RankByHeader: false},
				&fwkdl.EndpointMetadata{Address: "10.0.0.1", Port: tc.port, RankIndex: tc.rank, RankByHeader: false},
			))
			assert.Equal(t, "10.0.0.1:"+tc.port, request.Headers[routing.PrefillEndpointHeader])
			assert.Equal(t, tc.wantRank, request.Headers[routing.PrefillDataParallelRankHeader])
		}
	})
}

func TestHandler_Pick_PD_StampsPeerEndpointBeforePrefill(t *testing.T) {
	ctx := utils.NewTestContext(t)
	req := completionsRequest(testLongPrompt)

	profiles := map[string]scheduling.SchedulerProfile{
		defaultDecodeProfile:  &mockProfile{},
		DefaultPrefillProfile: &mockProfile{},
	}

	decodeResult := makeProfileRunResult("pod1")
	profileResults := map[string]*scheduling.ProfileRunResult{defaultDecodeProfile: decodeResult}
	inputTokens := len(req.Body.Completions.Prompt.Raw) / averageCharactersPerToken
	injectPrefixCache(profileResults, 2, inputTokens) // few cached tokens → prefill needed

	decider, err := NewPrefixBasedPDDecider(PrefixBasedPDDeciderConfig{NonCachedTokens: 4})
	assert.NoError(t, err)
	h := NewDisaggProfileHandler(defaultDecodeProfile, DefaultPrefillProfile, "", decider, nil)

	got := h.Pick(ctx, req, profiles, profileResults)
	assert.ElementsMatch(t, []string{DefaultPrefillProfile}, profileNames(got), "prefill must run")

	peer, ok := scheduling.ReadRequestAttribute[scheduling.Endpoint](req, PeerEndpointAttributeKey)
	assert.True(t, ok, "peer endpoint attribute must be published before prefill runs")
	assert.Equal(t, decodeResult.TargetEndpoints[0], peer)
}

func TestHandler_Pick_PD_NoPeerEndpointWhenPrefillSkipped(t *testing.T) {
	ctx := utils.NewTestContext(t)
	req := completionsRequest(testLongPrompt)

	profiles := map[string]scheduling.SchedulerProfile{
		defaultDecodeProfile:  &mockProfile{},
		DefaultPrefillProfile: &mockProfile{},
	}

	profileResults := map[string]*scheduling.ProfileRunResult{defaultDecodeProfile: makeProfileRunResult("pod1")}
	inputTokens := len(req.Body.Completions.Prompt.Raw) / averageCharactersPerToken
	injectPrefixCache(profileResults, inputTokens, inputTokens) // fully cached → no prefill needed

	decider, err := NewPrefixBasedPDDecider(PrefixBasedPDDeciderConfig{NonCachedTokens: 4})
	assert.NoError(t, err)
	h := NewDisaggProfileHandler(defaultDecodeProfile, DefaultPrefillProfile, "", decider, nil)

	got := h.Pick(ctx, req, profiles, profileResults)
	assert.Empty(t, got, "prefill must be skipped")

	_, ok := scheduling.ReadRequestAttribute[scheduling.Endpoint](req, PeerEndpointAttributeKey)
	assert.False(t, ok, "peer endpoint attribute must not be published when prefill is skipped")
}

// ── StageOrder & PrefillFirst tests ──────────────────────────────────────────

func TestHandler_Factory_StageOrder(t *testing.T) {
	ctx := utils.NewTestContext(t)
	handle := handleWithDeciders(ctx)

	tests := []struct {
		name        string
		params      map[string]any
		expectErr   bool
		expectOrder StageOrder
	}{
		{
			name:        "default stageOrder is decode-first",
			params:      map[string]any{},
			expectErr:   false,
			expectOrder: StageOrderDecodeFirst,
		},
		{
			name: "stageOrder prefill-first (kebab-case)",
			params: map[string]any{
				"stageOrder": "prefill-first",
			},
			expectErr:   false,
			expectOrder: StageOrderPrefillFirst,
		},
		{
			name: "stageOrder PrefillFirst (PascalCase)",
			params: map[string]any{
				"stageOrder": "PrefillFirst",
			},
			expectErr:   false,
			expectOrder: StageOrderPrefillFirst,
		},
		{
			name: "stageOrder decode-first (explicit)",
			params: map[string]any{
				"stageOrder": "decode-first",
			},
			expectErr:   false,
			expectOrder: StageOrderDecodeFirst,
		},
		{
			name: "stageOrder DecodeFirst (PascalCase)",
			params: map[string]any{
				"stageOrder": "DecodeFirst",
			},
			expectErr:   false,
			expectOrder: StageOrderDecodeFirst,
		},
		{
			name: "invalid stageOrder returns error",
			params: map[string]any{
				"stageOrder": "INVALID_ORDER",
			},
			expectErr: true,
		},
		{
			name: "prefill-first with deciders.prefill returns error",
			params: map[string]any{
				"stageOrder": "prefill-first",
				"deciders": map[string]any{
					"prefill": PrefixBasedPDDeciderPluginType,
				},
			},
			expectErr: true,
		},
		{
			name: "prefill-first with deciders.encode succeeds",
			params: map[string]any{
				"stageOrder": "prefill-first",
				"deciders": map[string]any{
					"encode": AlwaysDisaggMulimodalPluginType,
				},
			},
			expectErr:   false,
			expectOrder: StageOrderPrefillFirst,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			b, _ := json.Marshal(tt.params)
			p, err := HandlerFactory("h", plugin.StrictDecoder(b), handle)
			if tt.expectErr {
				assert.Error(t, err)
				assert.Nil(t, p)
			} else {
				assert.NoError(t, err)
				assert.NotNil(t, p)
				h, ok := p.(*Handler)
				assert.True(t, ok)
				assert.Equal(t, tt.expectOrder, h.stageOrder)
			}
		})
	}
}

func TestHandler_Pick_PrefillFirst_PD(t *testing.T) {
	ctx := utils.NewTestContext(t)
	req := completionsRequest(testLongPrompt)

	profiles := map[string]scheduling.SchedulerProfile{
		defaultDecodeProfile:  &mockProfile{},
		DefaultPrefillProfile: &mockProfile{},
	}

	tests := []struct {
		name           string
		profileResults map[string]*scheduling.ProfileRunResult
		want           []string
	}{
		{
			name:           "prefill not run → run prefill",
			profileResults: map[string]*scheduling.ProfileRunResult{},
			want:           []string{DefaultPrefillProfile},
		},
		{
			name: "prefill done → run decode",
			profileResults: map[string]*scheduling.ProfileRunResult{
				DefaultPrefillProfile: makeProfileRunResult("pod1"),
			},
			want: []string{defaultDecodeProfile},
		},
		{
			name: "prefill failed (nil) → run decode",
			profileResults: map[string]*scheduling.ProfileRunResult{
				DefaultPrefillProfile: nil,
			},
			want: []string{defaultDecodeProfile},
		},
		{
			name: "decode done → done",
			profileResults: map[string]*scheduling.ProfileRunResult{
				DefaultPrefillProfile: makeProfileRunResult("pod1"),
				defaultDecodeProfile:  makeProfileRunResult("pod2"),
			},
			want: []string{},
		},
		{
			name: "decode failed (nil) → done",
			profileResults: map[string]*scheduling.ProfileRunResult{
				DefaultPrefillProfile: makeProfileRunResult("pod1"),
				defaultDecodeProfile:  nil,
			},
			want: []string{},
		},
		{
			name: "decode failed (0 endpoints) → done",
			profileResults: map[string]*scheduling.ProfileRunResult{
				DefaultPrefillProfile: makeProfileRunResult("pod1"),
				defaultDecodeProfile:  {TargetEndpoints: []scheduling.Endpoint{}},
			},
			want: []string{},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			h := NewDisaggProfileHandler(defaultDecodeProfile, DefaultPrefillProfile, "", nil, nil).
				WithStageOrder(StageOrderPrefillFirst)
			got := h.Pick(ctx, req, profiles, tt.profileResults)
			assert.ElementsMatch(t, tt.want, profileNames(got))
		})
	}
}

func TestHandler_Pick_PrefillFirst_EPD_Full(t *testing.T) {
	ctx := utils.NewTestContext(t)
	multimodalReq := chatRequest(true, false, false)
	textReq := chatRequest(false, false, false)

	profiles := map[string]scheduling.SchedulerProfile{
		defaultDecodeProfile:  &mockProfile{},
		DefaultPrefillProfile: &mockProfile{},
		defaultEncodeProfile:  &mockProfile{},
	}

	tests := []struct {
		name           string
		req            *scheduling.InferenceRequest
		encodeDecider  deciderPlugin
		profileResults map[string]*scheduling.ProfileRunResult
		want           []string
	}{
		{
			name:           "nothing run, multimodal → run prefill first",
			req:            multimodalReq,
			encodeDecider:  NewAlwaysDisaggEncodeDecider(),
			profileResults: map[string]*scheduling.ProfileRunResult{},
			want:           []string{DefaultPrefillProfile},
		},
		{
			name:          "prefill_done_multimodal_runs_decode_before_encode",
			req:           multimodalReq,
			encodeDecider: NewAlwaysDisaggEncodeDecider(),
			profileResults: map[string]*scheduling.ProfileRunResult{
				DefaultPrefillProfile: makeProfileRunResult("pod1"),
			},
			want: []string{defaultDecodeProfile},
		},
		{
			name:          "prefill_and_decode_done_multimodal_runs_encode",
			req:           multimodalReq,
			encodeDecider: NewAlwaysDisaggEncodeDecider(),
			profileResults: map[string]*scheduling.ProfileRunResult{
				DefaultPrefillProfile: makeProfileRunResult("pod1"),
				defaultDecodeProfile:  makeProfileRunResult("pod2"),
			},
			want: []string{defaultEncodeProfile},
		},
		{
			name:          "prefill_and_decode_done_text_only_skips_encode",
			req:           textReq,
			encodeDecider: NewAlwaysDisaggEncodeDecider(),
			profileResults: map[string]*scheduling.ProfileRunResult{
				DefaultPrefillProfile: makeProfileRunResult("pod1"),
				defaultDecodeProfile:  makeProfileRunResult("pod2"),
			},
			want: []string{},
		},
		{
			name:          "all three done → done",
			req:           multimodalReq,
			encodeDecider: NewAlwaysDisaggEncodeDecider(),
			profileResults: map[string]*scheduling.ProfileRunResult{
				DefaultPrefillProfile: makeProfileRunResult("pod1"),
				defaultEncodeProfile:  makeProfileRunResult("pod2"),
				defaultDecodeProfile:  makeProfileRunResult("pod3"),
			},
			want: []string{},
		},
		{
			name:          "prefill_failed_multimodal_runs_decode",
			req:           multimodalReq,
			encodeDecider: NewAlwaysDisaggEncodeDecider(),
			profileResults: map[string]*scheduling.ProfileRunResult{
				DefaultPrefillProfile: nil,
			},
			want: []string{defaultDecodeProfile},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			h := NewDisaggProfileHandler(
				defaultDecodeProfile, DefaultPrefillProfile, defaultEncodeProfile,
				nil, tt.encodeDecider,
			).WithStageOrder(StageOrderPrefillFirst)
			got := h.Pick(ctx, tt.req, profiles, tt.profileResults)
			assert.ElementsMatch(t, tt.want, profileNames(got))
		})
	}
}

func TestHandler_Pick_PrefillFirst_StampsPeerEndpointBeforeDecode(t *testing.T) {
	ctx := utils.NewTestContext(t)
	req := completionsRequest(testLongPrompt)

	profiles := map[string]scheduling.SchedulerProfile{
		defaultDecodeProfile:  &mockProfile{},
		DefaultPrefillProfile: &mockProfile{},
	}

	prefillResult := makeProfileRunResult("pod-prefill")
	profileResults := map[string]*scheduling.ProfileRunResult{
		DefaultPrefillProfile: prefillResult,
	}

	h := NewDisaggProfileHandler(defaultDecodeProfile, DefaultPrefillProfile, "", nil, nil).
		WithStageOrder(StageOrderPrefillFirst)

	got := h.Pick(ctx, req, profiles, profileResults)
	assert.ElementsMatch(t, []string{defaultDecodeProfile}, profileNames(got), "decode must run next")

	peer, ok := scheduling.ReadRequestAttribute[scheduling.Endpoint](req, PeerEndpointAttributeKey)
	assert.True(t, ok, "peer endpoint attribute must be published before decode runs")
	assert.Equal(t, prefillResult.TargetEndpoints[0], peer)
}

func TestHandler_Pick_PrefillFirst_NoPeerEndpointWhenPrefillFailed(t *testing.T) {
	ctx := utils.NewTestContext(t)
	req := completionsRequest(testLongPrompt)

	profiles := map[string]scheduling.SchedulerProfile{
		defaultDecodeProfile:  &mockProfile{},
		DefaultPrefillProfile: &mockProfile{},
	}

	// Prefill failed (nil result)
	h := NewDisaggProfileHandler(defaultDecodeProfile, DefaultPrefillProfile, "", nil, nil).
		WithStageOrder(StageOrderPrefillFirst)

	got := h.Pick(ctx, req, profiles, map[string]*scheduling.ProfileRunResult{
		DefaultPrefillProfile: nil,
	})
	assert.ElementsMatch(t, []string{defaultDecodeProfile}, profileNames(got), "decode must run next")

	_, ok := scheduling.ReadRequestAttribute[scheduling.Endpoint](req, PeerEndpointAttributeKey)
	assert.False(t, ok, "peer endpoint attribute must not be published when prefill failed")
}

func TestHandler_Pick_PrefillFirst_CustomProfiles(t *testing.T) {
	ctx := utils.NewTestContext(t)

	profiles := map[string]scheduling.SchedulerProfile{
		customDecodeProfile:  &mockProfile{},
		customPrefillProfile: &mockProfile{},
		customEncodeProfile:  &mockProfile{},
	}

	h := NewDisaggProfileHandler(
		customDecodeProfile, customPrefillProfile, customEncodeProfile,
		nil, NewAlwaysDisaggEncodeDecider(),
	).WithStageOrder(StageOrderPrefillFirst)

	req := chatRequest(true, false, false)

	// Stage 1: prefill not run → run prefill
	got := h.Pick(ctx, req, profiles, map[string]*scheduling.ProfileRunResult{})
	assert.ElementsMatch(t, []string{customPrefillProfile}, profileNames(got))

	// Stage 2: prefill done → run decode
	results := map[string]*scheduling.ProfileRunResult{
		customPrefillProfile: makeProfileRunResult("pod1"),
	}
	got = h.Pick(ctx, req, profiles, results)
	assert.ElementsMatch(t, []string{customDecodeProfile}, profileNames(got))

	// Stage 3: decode done, multimodal → run encode
	results[customDecodeProfile] = makeProfileRunResult("pod2")
	got = h.Pick(ctx, req, profiles, results)
	assert.ElementsMatch(t, []string{customEncodeProfile}, profileNames(got))
}

// The encode profile runs last in both stage orders, so its decider and its plugins
// see the endpoint that reads the encoder output.
func TestHandler_Pick_Encode_PublishesReader(t *testing.T) {
	profiles := map[string]scheduling.SchedulerProfile{
		defaultDecodeProfile:  &mockProfile{},
		DefaultPrefillProfile: &mockProfile{},
		defaultEncodeProfile:  &mockProfile{},
	}
	embeddings := func() *scheduling.InferenceRequest {
		req := chatRequest(true, false, false)
		req.Headers = map[string]string{":path": "/v1/embeddings"}
		return req
	}
	busyDecider, err := NewPrefixBasedPDDecider(PrefixBasedPDDeciderConfig{NonCachedTokens: 1, PrefillBusyTokens: 1000})
	require.NoError(t, err)

	tests := []struct {
		name       string
		stageOrder StageOrder
		pdDecider  deciderPlugin
		req        *scheduling.InferenceRequest
		wantOrder  []string
		wantReader string
	}{
		{"decode_first_with_prefill", StageOrderDecodeFirst, newAlwaysDisaggPDDecider(), chatRequest(true, false, false),
			[]string{defaultDecodeProfile, DefaultPrefillProfile, defaultEncodeProfile}, DefaultPrefillProfile},
		{"decode_first_prefill_declined", StageOrderDecodeFirst, &mockPDDecider{allow: false}, chatRequest(true, false, false),
			[]string{defaultDecodeProfile, defaultEncodeProfile}, defaultDecodeProfile},
		{"decode_first_prefill_busy", StageOrderDecodeFirst, busyDecider, withPrompt(chatRequest(true, false, false), testLongPrompt),
			[]string{defaultDecodeProfile, DefaultPrefillProfile, defaultEncodeProfile}, defaultDecodeProfile},
		{"prefill_first", StageOrderPrefillFirst, nil, chatRequest(true, false, false),
			[]string{DefaultPrefillProfile, defaultDecodeProfile, defaultEncodeProfile}, DefaultPrefillProfile},
		{"prefill_first_without_pd_route", StageOrderPrefillFirst, nil, embeddings(),
			[]string{defaultDecodeProfile, defaultEncodeProfile}, defaultDecodeProfile},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ctx := t.Context()
			encodeDecider := &mockEncodeDecider{allow: true}
			h := NewDisaggProfileHandler(defaultDecodeProfile, DefaultPrefillProfile, defaultEncodeProfile,
				tt.pdDecider, encodeDecider).WithStageOrder(tt.stageOrder)

			results := map[string]*scheduling.ProfileRunResult{}
			var order []string
			for next := h.Pick(ctx, tt.req, profiles, results); len(next) > 0; next = h.Pick(ctx, tt.req, profiles, results) {
				name := profileNames(next)[0]
				order = append(order, name)
				if name == defaultEncodeProfile {
					peer, ok := scheduling.ReadRequestAttribute[scheduling.Endpoint](tt.req, PeerEndpointAttributeKey)
					require.True(t, ok)
					assert.Equal(t, tt.wantReader, peer.GetMetadata().ID.Name)
				}
				results[name] = makeProfileRunResult(name)
				results[name].TargetEndpoints[0].Put(attrconcurrency.InFlightLoadDataKey, inFlight(1000))
				injectPrefixCache(results, 0, len(testLongPrompt)/averageCharactersPerToken)
			}
			assert.Equal(t, tt.wantOrder, order)
			require.Len(t, encodeDecider.asked, 1)
			assert.Equal(t, tt.wantReader, encodeDecider.asked[0].GetMetadata().ID.Name)
		})
	}
}

// A prefill endpoint that gets busy while the encode profile runs still prefills the
// request: the encode endpoint was picked for it.
func TestHandler_Pick_Encode_PrefillPickIsFinal(t *testing.T) {
	ctx := t.Context()
	decider, err := NewPrefixBasedPDDecider(PrefixBasedPDDeciderConfig{NonCachedTokens: 1, PrefillBusyTokens: 1000})
	require.NoError(t, err)
	h := NewDisaggProfileHandler(defaultDecodeProfile, DefaultPrefillProfile, defaultEncodeProfile, decider, NewAlwaysDisaggEncodeDecider())
	profiles := map[string]scheduling.SchedulerProfile{
		defaultDecodeProfile:  &mockProfile{},
		DefaultPrefillProfile: &mockProfile{},
		defaultEncodeProfile:  &mockProfile{},
	}
	req := withPrompt(chatRequest(true, false, false), testLongPrompt)
	results := map[string]*scheduling.ProfileRunResult{
		defaultDecodeProfile:  makeProfileRunResult("decode"),
		DefaultPrefillProfile: makeProfileRunResult("prefill"),
	}
	injectPrefixCache(results, 0, len(testLongPrompt)/averageCharactersPerToken)
	prefillEndpoint := results[DefaultPrefillProfile].TargetEndpoints[0]
	prefillEndpoint.Put(attrconcurrency.InFlightLoadDataKey, inFlight(999))
	require.Equal(t, []string{defaultEncodeProfile}, profileNames(h.Pick(ctx, req, profiles, results)))

	results[defaultEncodeProfile] = makeProfileRunResult("encode")
	prefillEndpoint.Put(attrconcurrency.InFlightLoadDataKey, inFlight(1000))
	require.Empty(t, h.Pick(ctx, req, profiles, results))

	res, err := h.ProcessResults(ctx, req, results)
	require.NoError(t, err)
	assert.Contains(t, res.ProfileResults, DefaultPrefillProfile)
}

func TestHandler_ProcessResults_PrefillFirst(t *testing.T) {
	h := NewDisaggProfileHandler(defaultDecodeProfile, DefaultPrefillProfile, "", nil, nil).
		WithStageOrder(StageOrderPrefillFirst)

	results := map[string]*scheduling.ProfileRunResult{
		defaultDecodeProfile:  makeProfileRunResult("decode-pod"),
		DefaultPrefillProfile: makeProfileRunResult("prefill-pod"),
	}

	req := &scheduling.InferenceRequest{Headers: map[string]string{}}
	res, err := h.ProcessResults(context.Background(), req, results)
	assert.NoError(t, err)
	assert.Equal(t, defaultDecodeProfile, res.PrimaryProfileName)
	assert.Contains(t, res.ProfileResults, defaultDecodeProfile)
	assert.Contains(t, res.ProfileResults, DefaultPrefillProfile)
}

func TestHandler_Pick_EnvelopeParsedPath(t *testing.T) {
	ctx := t.Context()
	profiles := map[string]scheduling.SchedulerProfile{
		defaultDecodeProfile:  &mockProfile{},
		DefaultPrefillProfile: &mockProfile{},
	}

	tests := []struct {
		name        string
		headers     map[string]string
		body        *fwkrequest.InferenceRequestBody
		wantPrefill bool
	}{
		{
			name:        "vertex_chat_completions_grpc",
			headers:     map[string]string{":path": "/google.cloud.aiplatform.v1.PredictionService/ChatCompletions"},
			body:        &fwkrequest.InferenceRequestBody{ParsedPath: reqcommon.PathChatCompletions},
			wantPrefill: true,
		},
		{
			name:        "vertex_stream_raw_predict_grpc",
			headers:     map[string]string{":path": "/google.cloud.aiplatform.v1beta1.PredictionService/StreamRawPredict"},
			body:        &fwkrequest.InferenceRequestBody{ParsedPath: reqcommon.PathResponses},
			wantPrefill: true,
		},
		{
			name:        "vertex_raw_predict_grpc",
			headers:     map[string]string{":path": "/google.cloud.aiplatform.v1.PredictionService/RawPredict"},
			body:        &fwkrequest.InferenceRequestBody{ParsedPath: reqcommon.PathResponses},
			wantPrefill: true,
		},
		{
			name:        "vertex_unsupported_method_decode_only",
			headers:     map[string]string{":path": "/google.cloud.aiplatform.v1.PredictionService/Predict"},
			body:        &fwkrequest.InferenceRequestBody{},
			wantPrefill: false,
		},
		{
			name:        "vertex_nil_body_decode_only",
			headers:     map[string]string{":path": "/google.cloud.aiplatform.v1.PredictionService/ChatCompletions"},
			body:        nil,
			wantPrefill: false,
		},
		{
			name:        "non_pd_parsed_path_overrides_empty_wire_path",
			headers:     map[string]string{},
			body:        &fwkrequest.InferenceRequestBody{ParsedPath: reqcommon.PathEmbeddings},
			wantPrefill: false,
		},
	}

	for _, tt := range tests {
		newReq := func() *scheduling.InferenceRequest {
			return &scheduling.InferenceRequest{
				RequestID: "req-vertex-pd",
				Headers:   tt.headers,
				Body:      tt.body,
			}
		}

		t.Run("decode_first_"+tt.name, func(t *testing.T) {
			req := newReq()
			h := NewDisaggProfileHandler(defaultDecodeProfile, DefaultPrefillProfile, "",
				newAlwaysDisaggPDDecider(), nil)
			results := map[string]*scheduling.ProfileRunResult{
				defaultDecodeProfile: makeProfileRunResult("decode-pod"),
			}

			got := h.Pick(ctx, req, profiles, results)
			if tt.wantPrefill {
				assert.ElementsMatch(t, []string{DefaultPrefillProfile}, profileNames(got))
				return
			}
			assert.Empty(t, got)
			res, err := h.ProcessResults(ctx, req, results)
			require.NoError(t, err)
			assert.Contains(t, res.ProfileResults, defaultDecodeProfile)
			assert.NotContains(t, res.ProfileResults, DefaultPrefillProfile)
		})

		t.Run("prefill_first_"+tt.name, func(t *testing.T) {
			req := newReq()
			h := NewDisaggProfileHandler(defaultDecodeProfile, DefaultPrefillProfile, "", nil, nil).
				WithStageOrder(StageOrderPrefillFirst)
			results := map[string]*scheduling.ProfileRunResult{}

			got := h.Pick(ctx, req, profiles, results)
			if tt.wantPrefill {
				assert.ElementsMatch(t, []string{DefaultPrefillProfile}, profileNames(got))
				return
			}
			assert.ElementsMatch(t, []string{defaultDecodeProfile}, profileNames(got))
			results[defaultDecodeProfile] = makeProfileRunResult("decode-pod")
			assert.Empty(t, h.Pick(ctx, req, profiles, results))
			res, err := h.ProcessResults(ctx, req, results)
			require.NoError(t, err)
			assert.Contains(t, res.ProfileResults, defaultDecodeProfile)
			assert.NotContains(t, res.ProfileResults, DefaultPrefillProfile)
		})
	}
}
