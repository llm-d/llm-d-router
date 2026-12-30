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
	"encoding/json"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	k8stypes "k8s.io/apimachinery/pkg/types"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	attrmetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/metrics"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	tokenproducer "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/tokenizer"
	"github.com/llm-d/llm-d-router/test/utils"
)

const (
	testEndpointAddr = "10.0.0.1"
	testEndpointPort = "8000"

	// averageCharactersPerToken derives token counts from character-length
	// prompt fixtures in tests.
	averageCharactersPerToken = 4
)

// notPrefixCacheMatchInfo is a Cloneable type that is not *PrefixCacheMatchInfo, used to test type assertion failure.
type notPrefixCacheMatchInfo struct{}

func (n *notPrefixCacheMatchInfo) Clone() fwkdl.Cloneable { return &notPrefixCacheMatchInfo{} }

const (
	testTotalTokens = 10
	testBlockSize   = 1
)

func makeTestEndpointBase() scheduling.Endpoint {
	return scheduling.NewEndpoint(
		&fwkdl.EndpointMetadata{
			ID:      k8stypes.NamespacedName{Namespace: "default", Name: "test-pod"},
			Address: testEndpointAddr,
			Port:    testEndpointPort,
		},
		nil,
		fwkdl.NewAttributes(),
	)
}

func makeTestEndpoint(cachedTokens int) scheduling.Endpoint {
	ep := makeTestEndpointBase()
	ep.Put(attrprefix.PrefixCacheMatchInfoDataKey,
		attrprefix.NewPrefixCacheMatchInfo(cachedTokens, testTotalTokens, testBlockSize))
	return ep
}

// makeRequestWithTokens creates a completions request whose tokenized prompt carries
// the given token count, which getUserInputLenInTokens reads as the input length.
func makeRequestWithTokens(tokens int) *scheduling.InferenceRequest {
	return completionsRequest(strings.Repeat("x", tokens*averageCharactersPerToken))
}

// withTokens sets the tokenized prompt to carry n token IDs, which the decider reads
// as the input token count. Any existing tokenized prompt is preserved.
func withTokens(req *scheduling.InferenceRequest, n int) *scheduling.InferenceRequest {
	if req.Body.TokenizedRequest == nil {
		req.Body.TokenizedRequest = &fwkrequest.TokenizedRequest{}
	}
	req.Body.TokenizedRequest.Prompts = []fwkrequest.PromptTokens{{TokenIDs: make([]uint32, n)}}
	return req
}

func completionsRequestWithPrompt(prompt fwkrequest.Prompt) *scheduling.InferenceRequest {
	return &scheduling.InferenceRequest{
		Body: &fwkrequest.InferenceRequestBody{
			Completions: &fwkrequest.CompletionsRequest{
				Prompt: prompt,
			},
		},
	}
}

func embeddingsRequestWithInput(input fwkrequest.EmbeddingsInput) *scheduling.InferenceRequest {
	return &scheduling.InferenceRequest{
		Body: &fwkrequest.InferenceRequestBody{
			Embeddings: &fwkrequest.EmbeddingsRequest{
				Input: input,
			},
		},
	}
}

func TestGetUserInputLenInTokens(t *testing.T) {
	tests := []struct {
		name     string
		req      *scheduling.InferenceRequest
		wantMin  int // at least this many tokens
		wantZero bool
		want     int
	}{
		{
			name:    "completions prompt",
			req:     completionsRequest("hello world hello world"), // 23 chars → 5 tokens
			wantMin: 5,
		},
		{
			name:    "chat completions",
			req:     withTokens(chatRequest(false, false, false), 1),
			wantMin: 1,
		},
		{
			name: "completions string array prompt",
			req: &scheduling.InferenceRequest{
				Body: &fwkrequest.InferenceRequestBody{
					Completions: &fwkrequest.CompletionsRequest{
						Prompt: fwkrequest.Prompt{
							Strings: []string{"hello world", "foo bar baz"},
						},
					},
					TokenizedRequest: &fwkrequest.TokenizedRequest{Prompts: []fwkrequest.PromptTokens{{TokenIDs: make([]uint32, 5)}}},
				},
			},
			want: 5,
		},
		{
			name:     "empty completions prompt",
			req:      completionsRequest(""),
			wantZero: true,
		},
		{
			name: "completions prompt array",
			req: withTokens(completionsRequestWithPrompt(fwkrequest.Prompt{
				Strings: []string{"hello", "world"},
			}), 2),
			wantMin: 2,
		},
		{
			name: "completions token ids uses exact hint",
			req: withTokens(completionsRequestWithPrompt(fwkrequest.Prompt{
				TokenIDs: [][]uint32{{1, 2, 3, 4}},
			}), 4),
			want: 4,
		},
		{
			name: "embeddings input array",
			req: withTokens(embeddingsRequestWithInput(fwkrequest.EmbeddingsInput{
				Strings: []string{"hello", "world"},
			}), 2),
			wantMin: 2,
		},
		{
			name: "embeddings token ids uses exact hint",
			req: withTokens(embeddingsRequestWithInput(fwkrequest.EmbeddingsInput{
				TokenIDs: [][]uint32{{1, 2, 3}},
			}), 3),
			want: 3,
		},
		{
			name: "generate request returns exact token count",
			req: &scheduling.InferenceRequest{
				Body: &fwkrequest.InferenceRequestBody{
					Generate:         &fwkrequest.GenerateRequest{TokenIDs: []uint32{1, 2, 3, 4, 5, 6, 7}},
					TokenizedRequest: &fwkrequest.TokenizedRequest{Prompts: []fwkrequest.PromptTokens{{TokenIDs: make([]uint32, 7)}}},
				},
			},
			want: 7,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			tokens, err := getUserInputLenInTokens(tt.req)
			assert.NoError(t, err)
			switch {
			case tt.wantZero:
				assert.Zero(t, tokens)
			case tt.want > 0:
				assert.Equal(t, tt.want, tokens)
			default:
				assert.GreaterOrEqual(t, tokens, tt.wantMin)
			}
		})
	}
}

func TestPrefixBasedPDDeciderConfigValidation(t *testing.T) {
	tests := []struct {
		name      string
		config    PrefixBasedPDDeciderConfig
		expectErr bool
	}{
		{
			name:      "zero is valid",
			config:    PrefixBasedPDDeciderConfig{NonCachedTokens: 0},
			expectErr: false,
		},
		{
			name:      "positive is valid",
			config:    PrefixBasedPDDeciderConfig{NonCachedTokens: 100},
			expectErr: false,
		},
		{
			name:      "negative is invalid",
			config:    PrefixBasedPDDeciderConfig{NonCachedTokens: -1},
			expectErr: true,
		},
		{
			name:      "negative_prefill_busy_tokens",
			config:    PrefixBasedPDDeciderConfig{NonCachedTokens: 100, PrefillBusyTokens: -1},
			expectErr: true,
		},
		{
			name:      "decode_kv_cache_util_threshold_of_1",
			config:    PrefixBasedPDDeciderConfig{NonCachedTokens: 100, PrefillBusyTokens: 1, DecodeKVCacheUtilThreshold: 1},
			expectErr: false,
		},
		{
			name:      "decode_kv_cache_util_threshold_without_prefill_busy_tokens",
			config:    PrefixBasedPDDeciderConfig{NonCachedTokens: 100, DecodeKVCacheUtilThreshold: 0.9},
			expectErr: true,
		},
		{
			name:      "decode_kv_cache_util_threshold_above_1",
			config:    PrefixBasedPDDeciderConfig{NonCachedTokens: 100, PrefillBusyTokens: 1, DecodeKVCacheUtilThreshold: 80},
			expectErr: true,
		},
		{
			name:      "negative_decode_kv_cache_util_threshold",
			config:    PrefixBasedPDDeciderConfig{NonCachedTokens: 100, PrefillBusyTokens: 1, DecodeKVCacheUtilThreshold: -0.1},
			expectErr: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := NewPrefixBasedPDDecider(tt.config)
			if tt.expectErr {
				assert.Error(t, err)
			} else {
				assert.NoError(t, err)
			}
		})
	}
}

func TestPrefixBasedPDDeciderFactory(t *testing.T) {
	tests := []struct {
		name               string
		pluginName         string
		rawParams          string
		expectErr          bool
		expectNonCached    int
		expectPluginName   string
		expectProducerName string
	}{
		{
			name:             "default parameters (nil)",
			pluginName:       "my-decider",
			rawParams:        "",
			expectErr:        false,
			expectNonCached:  0,
			expectPluginName: "my-decider",
		},
		{
			name:             "custom nonCachedTokens",
			pluginName:       "custom-decider",
			rawParams:        `{"nonCachedTokens": 50}`,
			expectErr:        false,
			expectNonCached:  50,
			expectPluginName: "custom-decider",
		},
		{
			name:               "custom prefixMatchInfoProducerName",
			pluginName:         "precise-decider",
			rawParams:          `{"nonCachedTokens": 50, "prefixMatchInfoProducerName": "precise-prefix-cache-producer"}`,
			expectErr:          false,
			expectNonCached:    50,
			expectPluginName:   "precise-decider",
			expectProducerName: "precise-prefix-cache-producer",
		},
		{
			name:       "negative nonCachedTokens",
			pluginName: "bad-decider",
			rawParams:  `{"nonCachedTokens": -5}`,
			expectErr:  true,
		},
		{
			name:       "invalid json",
			pluginName: "bad-json",
			rawParams:  `{invalid}`,
			expectErr:  true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var raw json.RawMessage
			if tt.rawParams != "" {
				raw = json.RawMessage(tt.rawParams)
			}

			p, err := PrefixBasedPDDeciderPluginFactory(tt.pluginName, fwkplugin.StrictDecoder(raw), nil)
			if tt.expectErr {
				assert.Error(t, err)
				assert.Nil(t, p)
				return
			}

			require.NoError(t, err)
			require.NotNil(t, p)

			decider, ok := p.(*PrefixBasedPDDecider)
			require.True(t, ok)
			assert.Equal(t, tt.expectPluginName, decider.TypedName().Name)
			assert.Equal(t, tt.expectNonCached, decider.config.NonCachedTokens)
			// An empty expectProducerName resolves to the default approximate-prefix producer.
			assert.Equal(t,
				attrprefix.PrefixCacheMatchInfoDataKey.WithNonEmptyProducerName(tt.expectProducerName),
				decider.prefixMatchInfoDataKey())
		})
	}
}

func TestPrefixBasedPDDecider_Consumes(t *testing.T) {
	const preciseName = "precise-prefix-cache-producer"

	tests := []struct {
		name        string
		producer    string
		expectedKey fwkplugin.DataKey
	}{
		{
			name:        "default producer",
			expectedKey: attrprefix.PrefixCacheMatchInfoDataKey,
		},
		{
			name:        "named producer",
			producer:    preciseName,
			expectedKey: attrprefix.PrefixCacheMatchInfoDataKey.WithNonEmptyProducerName(preciseName),
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			decider, err := NewPrefixBasedPDDecider(PrefixBasedPDDeciderConfig{
				NonCachedTokens:             4,
				PrefixMatchInfoProducerName: tt.producer,
			})
			require.NoError(t, err)

			consumed := decider.Consumes()
			assert.Contains(t, consumed.Required, tt.expectedKey)
			assert.Contains(t, consumed.Required, tokenproducer.TokenizedPromptDataKey)
			assert.NotContains(t, consumed.Required, attrconcurrency.InFlightLoadDataKey)
			if tt.expectedKey != attrprefix.PrefixCacheMatchInfoDataKey {
				assert.NotContains(t, consumed.Required, attrprefix.PrefixCacheMatchInfoDataKey)
			}
		})
	}
}

// Requiring the in-flight load makes the loader create its default producer,
// and the startup data graph must accept the decider next to it.
func TestPrefixBasedPDDecider_ConsumesInFlightLoadForPrefillBusyTokens(t *testing.T) {
	decider, err := NewPrefixBasedPDDecider(PrefixBasedPDDeciderConfig{NonCachedTokens: 4, PrefillBusyTokens: 100})
	require.NoError(t, err)
	assert.Contains(t, decider.Consumes().Required, attrconcurrency.InFlightLoadDataKey)

	named, err := NewPrefixBasedPDDecider(PrefixBasedPDDeciderConfig{NonCachedTokens: 4, PrefillBusyTokens: 100, InFlightLoadProducerName: "admission-load"})
	require.NoError(t, err)
	assert.Contains(t, named.Consumes().Required, attrconcurrency.InFlightLoadDataKey.WithNonEmptyProducerName("admission-load"))
	assert.NotContains(t, named.Consumes().Required, attrconcurrency.InFlightLoadDataKey)

	limited, err := NewPrefixBasedPDDecider(PrefixBasedPDDeciderConfig{NonCachedTokens: 4, PrefillBusyTokens: 100, DecodeKVCacheUtilThreshold: 0.8})
	require.NoError(t, err)
	kvCacheSample := attrmetrics.ScalarSampleDataKey(fwkdl.ScalarFieldKVCacheUsagePercent)
	assert.Contains(t, limited.Consumes().Required, kvCacheSample)
	assert.NotContains(t, decider.Consumes().Required, kvCacheSample)

	h := NewDisaggProfileHandler(defaultDecodeProfile, DefaultPrefillProfile, "", decider, nil)
	_, err = datalayer.ValidateAndOrderDataDependencies([]fwkplugin.Plugin{
		&tokenizedPromptTestProducer{}, &prefixMatchTestProducer{}, &inFlightLoadTestProducer{}, decider, h,
	})
	require.NoError(t, err)
}

func TestPrefixBasedPDDecider_AcceptPrefillPick(t *testing.T) {
	on := PrefixBasedPDDeciderConfig{NonCachedTokens: 4, PrefillBusyTokens: 1000}
	limited := on
	limited.DecodeKVCacheUtilThreshold = 0.8
	scrapedWithoutKVCache := scrapedKVCache(0.5)
	scrapedWithoutKVCache.UpdateTime = scrapedWithoutKVCache.UpdateTime.Add(time.Second)
	tests := []struct {
		name   string
		config PrefixBasedPDDeciderConfig
		load   fwkdl.Cloneable
		decode *fwkdl.Metrics
		accept bool
	}{
		{name: "off", config: PrefixBasedPDDeciderConfig{NonCachedTokens: 4}, load: inFlight(1 << 20), accept: true},
		{name: "below_the_threshold", config: on, load: inFlight(999), accept: true},
		{name: "at_the_threshold", config: on, load: inFlight(1000), accept: false},
		{name: "full_decode_cache_without_a_limit", config: on, load: inFlight(1000), decode: scrapedKVCache(1), accept: false},
		{name: "decode_cache_below_the_limit", config: limited, load: inFlight(1000), decode: scrapedKVCache(0.79), accept: false},
		{name: "decode_cache_at_the_limit", config: limited, load: inFlight(1000), decode: scrapedKVCache(0.8), accept: true},
		{name: "decode_endpoint_never_scraped", config: limited, load: inFlight(1000), accept: true},
		{name: "decode_cache_missing_in_the_latest_scrape", config: limited, load: inFlight(1000), decode: scrapedWithoutKVCache, accept: true},
		{name: "no_load_on_the_prefill_endpoint", config: on, accept: true},
		{name: "unexpected_load_type", config: on, load: &notPrefixCacheMatchInfo{}, accept: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			decider, err := NewPrefixBasedPDDecider(tt.config)
			require.NoError(t, err)
			decode := scheduling.NewEndpoint(&fwkdl.EndpointMetadata{}, tt.decode, fwkdl.NewAttributes())
			prefill := makeTestEndpointBase()
			if tt.load != nil {
				prefill.Put(attrconcurrency.InFlightLoadDataKey, tt.load)
			}

			assert.Equal(t, tt.accept, decider.acceptPrefillPick(t.Context(), decode, prefill))
		})
	}
}

// scrapedKVCache returns metrics as a scrape that reported usage writes them.
func scrapedKVCache(usage float64) *fwkdl.Metrics {
	at := time.Now()
	samples := fwkdl.NewScalarSampleUpdate(nil, "vllm", at, 0)
	samples.Observe(fwkdl.ScalarFieldKVCacheUsagePercent, usage)
	return &fwkdl.Metrics{KVCacheUsagePercent: usage, UpdateTime: at, ScalarSamples: samples.Result()}
}

func inFlight(tokens int64) *attrconcurrency.InFlightLoad {
	return &attrconcurrency.InFlightLoad{Tokens: tokens}
}

type inFlightLoadTestProducer struct{}

func (p *inFlightLoadTestProducer) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "in-flight-load-test-producer", Name: "in-flight-load-test-producer"}
}

func (p *inFlightLoadTestProducer) Produces() map[fwkplugin.DataKey]any {
	return map[fwkplugin.DataKey]any{attrconcurrency.InFlightLoadDataKey: attrconcurrency.InFlightLoad{}}
}

func TestDisaggregate(t *testing.T) {
	ctx := utils.NewTestContext(t)

	tests := []struct {
		name               string
		nonCachedTokens    int
		promptTokens       int
		request            *scheduling.InferenceRequest
		endpoint           scheduling.Endpoint
		expectDisaggregate bool
		expectErr          bool
	}{
		{
			name:               "threshold zero disables disaggregation",
			nonCachedTokens:    0,
			request:            makeRequestWithTokens(10),
			endpoint:           makeTestEndpoint(5),
			expectDisaggregate: false,
		},
		{
			name:               "threshold zero with nil endpoint disables disaggregation",
			nonCachedTokens:    0,
			request:            makeRequestWithTokens(10),
			endpoint:           nil,
			expectDisaggregate: false,
		},
		{
			name:               "nil endpoint returns false",
			nonCachedTokens:    5,
			request:            makeRequestWithTokens(10),
			endpoint:           nil,
			expectDisaggregate: false,
		},
		{
			name:               "input shorter than promptTokens threshold",
			nonCachedTokens:    5,
			promptTokens:       20,
			request:            makeRequestWithTokens(10),
			endpoint:           makeTestEndpoint(0),
			expectDisaggregate: false,
		},
		{
			name:            "negative promptTokens is invalid",
			nonCachedTokens: 5,
			promptTokens:    -1,
			request:         makeRequestWithTokens(10),
			endpoint:        makeTestEndpoint(0),
			expectErr:       true,
		},
		{
			name:               "input shorter than threshold",
			nonCachedTokens:    20,
			request:            makeRequestWithTokens(10),
			endpoint:           makeTestEndpoint(0),
			expectDisaggregate: false,
		},
		{
			name:               "input equals promptTokens threshold",
			nonCachedTokens:    5,
			promptTokens:       10,
			request:            makeRequestWithTokens(10),
			endpoint:           makeTestEndpoint(5),
			expectDisaggregate: true,
		},
		{
			name:               "non-cached suffix below threshold",
			nonCachedTokens:    5,
			request:            makeRequestWithTokens(10),
			endpoint:           makeTestEndpoint(8),
			expectDisaggregate: false,
		},
		{
			name:               "non-cached suffix equals threshold",
			nonCachedTokens:    5,
			request:            makeRequestWithTokens(10),
			endpoint:           makeTestEndpoint(5),
			expectDisaggregate: true,
		},
		{
			name:               "non-cached suffix above threshold",
			nonCachedTokens:    3,
			request:            makeRequestWithTokens(10),
			endpoint:           makeTestEndpoint(2),
			expectDisaggregate: true,
		},
		{
			name:               "fully cached prompt",
			nonCachedTokens:    1,
			request:            makeRequestWithTokens(10),
			endpoint:           makeTestEndpoint(10),
			expectDisaggregate: false,
		},
		{
			name:               "no cache hit at all",
			nonCachedTokens:    5,
			request:            makeRequestWithTokens(10),
			endpoint:           makeTestEndpoint(0),
			expectDisaggregate: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			decider, err := NewPrefixBasedPDDecider(PrefixBasedPDDeciderConfig{
				NonCachedTokens: tt.nonCachedTokens,
				PromptTokens:    tt.promptTokens,
			})
			if tt.expectErr {
				require.Error(t, err)
				return
			}
			require.NoError(t, err)

			result := decider.disaggregate(ctx, tt.request, tt.endpoint)
			assert.Equal(t, tt.expectDisaggregate, result)
		})
	}
}

// TestDisaggregate_UsesUnweightedCachedBlockCount reproduces the #1047
// RAM-cache misrouting scenario. The precise prefix cache scorer stores a
// device-tier-weighted match score in matchBlocks (RAM tier = 0.8), but the
// literal cached-block count lives in cachedBlockCount. The decider must use
// the unweighted count so a mostly-RAM-cached prompt is not pushed onto the
// remote-prefill path.
//
// Issue parameters: blockSize=16, inputTokens=4096, a 240-block contiguous hit
// (3840 cached tokens, real non-cached suffix 256), threshold 512.
func TestDisaggregate_UsesUnweightedCachedBlockCount(t *testing.T) {
	ctx := utils.NewTestContext(t)

	const (
		blockSize        = 16
		inputTokens      = 4096
		totalBlocks      = inputTokens / blockSize // 256
		cachedBlocks     = 240                     // contiguous hit (3840 tokens)
		ramWeightedScore = 192                     // int(240 * 0.8) as stored in matchBlocks
		nonCachedTokens  = 512
	)

	newEndpoint := func(info *attrprefix.PrefixCacheMatchInfo) scheduling.Endpoint {
		ep := makeTestEndpointBase()
		ep.Put(attrprefix.PrefixCacheMatchInfoDataKey, info)
		return ep
	}
	// Each scenario uses its own request: the decider memoizes its decision on
	// the request, and production only ever pairs one request with one endpoint.
	newRequest := func() *scheduling.InferenceRequest {
		return withTokens(completionsRequestWithPrompt(fwkrequest.Prompt{}), inputTokens)
	}

	decider, err := NewPrefixBasedPDDecider(PrefixBasedPDDeciderConfig{NonCachedTokens: nonCachedTokens})
	require.NoError(t, err)

	// Fixed behavior: cachedBlockCount carries the true 240 blocks, so
	// nonCached = 4096 - 240*16 = 256 < 512 → decode-only (no remote prefill).
	fixed := newEndpoint(attrprefix.NewPrefixCacheMatchInfo(ramWeightedScore, totalBlocks, blockSize).
		WithCachedBlockCount(cachedBlocks))
	assert.False(t, decider.disaggregate(ctx, newRequest(), fixed),
		"RAM-cached prefix must stay decode-only when the unweighted cached-block count is used")

	// Buggy behavior guard: if only the tier-weighted score (192) were
	// available as the block count, nonCached = 4096 - 192*16 = 1024 >= 512
	// would misroute to remote prefill.
	weightedOnly := newEndpoint(attrprefix.NewPrefixCacheMatchInfo(ramWeightedScore, totalBlocks, blockSize))
	assert.True(t, decider.disaggregate(ctx, newRequest(), weightedOnly),
		"sanity: the tier-weighted score alone undercounts cached blocks and misroutes")
}

func TestDisaggregateNoPrefixInfo(t *testing.T) {
	ctx := utils.NewTestContext(t)

	ep := makeTestEndpointBase()

	decider, err := NewPrefixBasedPDDecider(PrefixBasedPDDeciderConfig{NonCachedTokens: 5})
	require.NoError(t, err)

	assert.False(t, decider.disaggregate(ctx, makeRequestWithTokens(100), ep))
}

func TestDisaggregateWrongPrefixInfoType(t *testing.T) {
	ctx := utils.NewTestContext(t)

	ep := makeTestEndpointBase()
	ep.Put(attrprefix.PrefixCacheMatchInfoDataKey, &notPrefixCacheMatchInfo{})

	decider, err := NewPrefixBasedPDDecider(PrefixBasedPDDeciderConfig{NonCachedTokens: 5})
	require.NoError(t, err)

	assert.False(t, decider.disaggregate(ctx, makeRequestWithTokens(100), ep))
}

func TestDisaggregateWithNamedProducer(t *testing.T) {
	ctx := utils.NewTestContext(t)

	const preciseName = "precise-prefix-cache-producer"
	preciseKey := attrprefix.PrefixCacheMatchInfoDataKey.WithNonEmptyProducerName(preciseName)

	decider, err := NewPrefixBasedPDDecider(PrefixBasedPDDeciderConfig{
		NonCachedTokens:             5,
		PrefixMatchInfoProducerName: preciseName,
	})
	require.NoError(t, err)

	ep := makeTestEndpointBase()
	ep.Put(preciseKey, attrprefix.NewPrefixCacheMatchInfo(2, testTotalTokens, testBlockSize))

	assert.True(t, decider.disaggregate(ctx, makeRequestWithTokens(10), ep))
}

// An uncached prompt above the threshold stays decode-only when the decode
// engine would compute the whole prompt instead of loading the transferred KV.
func TestDisaggregate_DecodeSkipsExternalKV(t *testing.T) {
	ctx := utils.NewTestContext(t)

	tests := []struct {
		name               string
		path               string
		parsedPath         string
		payload            fwkrequest.PayloadMap
		expectDisaggregate bool
	}{
		{
			name:               "completions_logprobs",
			path:               reqcommon.PathCompletions,
			payload:            fwkrequest.PayloadMap{reqcommon.FieldLogprobs: float64(1)},
			expectDisaggregate: true,
		},
		{
			name:    "completions_echo_logprobs",
			path:    reqcommon.PathCompletions,
			payload: fwkrequest.PayloadMap{reqcommon.FieldEcho: true, reqcommon.FieldLogprobs: float64(1)},
		},
		{
			name:    "chat_prompt_logprobs",
			path:    reqcommon.PathChatCompletions,
			payload: fwkrequest.PayloadMap{reqcommon.FieldPromptLogprobs: float64(1)},
		},
		{
			name:    "chat_echo",
			path:    reqcommon.PathChatCompletions,
			payload: fwkrequest.PayloadMap{reqcommon.FieldEcho: true},
		},
		{
			name:    "vllm_generate_prompt_logprobs",
			path:    reqcommon.PathVLLMGenerate,
			payload: fwkrequest.PayloadMap{reqcommon.FieldSamplingParams: json.RawMessage(`{"prompt_logprobs":0}`)},
		},
		{
			name:    "chat_beam_search",
			path:    reqcommon.PathChatCompletions,
			payload: fwkrequest.PayloadMap{reqcommon.FieldUseBeamSearch: true, reqcommon.FieldN: float64(4)},
		},
		{
			name:    "completions_beam_search",
			path:    reqcommon.PathCompletions,
			payload: fwkrequest.PayloadMap{reqcommon.FieldUseBeamSearch: true, reqcommon.FieldN: float64(4)},
		},
		{
			name:    "completions_beam_search_number",
			path:    reqcommon.PathCompletions,
			payload: fwkrequest.PayloadMap{reqcommon.FieldUseBeamSearch: float64(1)},
		},
		{
			name:               "completions_beam_search_number_zero",
			path:               reqcommon.PathCompletions,
			payload:            fwkrequest.PayloadMap{reqcommon.FieldUseBeamSearch: float64(0)},
			expectDisaggregate: true,
		},
		{
			name:               "completions_beam_search_string_false",
			path:               reqcommon.PathCompletions,
			payload:            fwkrequest.PayloadMap{reqcommon.FieldUseBeamSearch: "false"},
			expectDisaggregate: true,
		},
		{
			name:               "chat_beam_search_false",
			path:               reqcommon.PathChatCompletions,
			payload:            fwkrequest.PayloadMap{reqcommon.FieldUseBeamSearch: false},
			expectDisaggregate: true,
		},
		{
			name:               "sglang_generate_prompt_logprobs",
			path:               reqcommon.PathSGLangGenerate,
			payload:            fwkrequest.PayloadMap{reqcommon.FieldSamplingParams: json.RawMessage(`{"prompt_logprobs":0}`)},
			expectDisaggregate: true,
		},
		{
			name:       "envelope_chat_prompt_logprobs",
			path:       "/google.cloud.aiplatform.v1.PredictionService/ChatCompletions",
			parsedPath: reqcommon.PathChatCompletions,
			payload:    fwkrequest.PayloadMap{reqcommon.FieldPromptLogprobs: float64(0)},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			decider, err := NewPrefixBasedPDDecider(PrefixBasedPDDeciderConfig{NonCachedTokens: 5})
			require.NoError(t, err)
			req := makeRequestWithTokens(10)
			req.Headers = map[string]string{":path": tt.path}
			req.Body.ParsedPath = tt.parsedPath
			req.Body.Payload = tt.payload

			assert.Equal(t, tt.expectDisaggregate, decider.disaggregate(ctx, req, makeTestEndpoint(0)))
		})
	}
}

func TestWithName(t *testing.T) {
	decider, err := NewPrefixBasedPDDecider(PrefixBasedPDDeciderConfig{NonCachedTokens: 0})
	require.NoError(t, err)

	decider.WithName("my-decider")
	assert.Equal(t, "my-decider", decider.TypedName().Name)

	decider.WithName("renamed")
	assert.Equal(t, "renamed", decider.TypedName().Name)
}

// withHeaders returns req with Headers set to the given map. Existing entries
// are replaced.
func withHeaders(req *scheduling.InferenceRequest, headers map[string]string) *scheduling.InferenceRequest {
	req.Headers = headers
	return req
}

// resultWithEndpoint builds a SchedulingResult with a single decode endpoint
// under the "decode" primary profile. Passing nil produces a result whose
// primary profile has a nil endpoint slot.
func resultWithEndpoint(ep scheduling.Endpoint) *scheduling.SchedulingResult {
	return &scheduling.SchedulingResult{
		PrimaryProfileName: "decode",
		ProfileResults: map[string]*scheduling.ProfileRunResult{
			"decode": {TargetEndpoints: []scheduling.Endpoint{ep}},
		},
	}
}

func TestPreRequest_ConditionalDecodeGate(t *testing.T) {
	ctx := utils.NewTestContext(t)

	preferIfAvailable := map[string]string{"prefer": "if-available"}
	returnMinimal := map[string]string{"prefer": "return=minimal"}

	// endpointNoAttr is a decode endpoint whose attributes carry no
	// PrefixCacheMatchInfo entry (simulates missing prefix-cache producer).
	endpointNoAttr := makeTestEndpointBase()

	// endpointWrongType puts a Cloneable of the wrong concrete type under the
	// PrefixCacheMatchInfo key.
	endpointWrongType := makeTestEndpointBase()
	endpointWrongType.Put(attrprefix.PrefixCacheMatchInfoDataKey, &notPrefixCacheMatchInfo{})

	tests := []struct {
		name            string
		nonCachedTokens int
		promptTokens    int
		headers         map[string]string
		result          *scheduling.SchedulingResult
		request         *scheduling.InferenceRequest
		wantReject      bool
	}{
		{
			name:            "no Prefer header forwards even without cache",
			nonCachedTokens: 5,
			headers:         nil,
			result:          nil,
			request:         makeRequestWithTokens(10),
			wantReject:      false,
		},
		{
			name:            "unrelated Prefer token forwards even without cache",
			nonCachedTokens: 5,
			headers:         returnMinimal,
			result:          nil,
			request:         makeRequestWithTokens(10),
			wantReject:      false,
		},
		{
			name:            "threshold zero disables the gate",
			nonCachedTokens: 0,
			headers:         preferIfAvailable,
			result:          resultWithEndpoint(makeTestEndpoint(0)),
			request:         makeRequestWithTokens(10),
			wantReject:      false,
		},
		{
			name:            "nil scheduling result rejects",
			nonCachedTokens: 5,
			headers:         preferIfAvailable,
			result:          nil,
			request:         makeRequestWithTokens(10),
			wantReject:      true,
		},
		{
			name:            "unknown primary profile rejects",
			nonCachedTokens: 5,
			headers:         preferIfAvailable,
			result: &scheduling.SchedulingResult{
				PrimaryProfileName: "decode",
				ProfileResults: map[string]*scheduling.ProfileRunResult{
					"other": {TargetEndpoints: []scheduling.Endpoint{makeTestEndpoint(10)}},
				},
			},
			request:    makeRequestWithTokens(10),
			wantReject: true,
		},
		{
			name:            "nil primary profile rejects",
			nonCachedTokens: 5,
			headers:         preferIfAvailable,
			result: &scheduling.SchedulingResult{
				PrimaryProfileName: "decode",
				ProfileResults:     map[string]*scheduling.ProfileRunResult{"decode": nil},
			},
			request:    makeRequestWithTokens(10),
			wantReject: true,
		},
		{
			name:            "empty TargetEndpoints rejects",
			nonCachedTokens: 5,
			headers:         preferIfAvailable,
			result: &scheduling.SchedulingResult{
				PrimaryProfileName: "decode",
				ProfileResults: map[string]*scheduling.ProfileRunResult{
					"decode": {TargetEndpoints: nil},
				},
			},
			request:    makeRequestWithTokens(10),
			wantReject: true,
		},
		{
			name:            "nil endpoint rejects",
			nonCachedTokens: 5,
			headers:         preferIfAvailable,
			result:          resultWithEndpoint(nil),
			request:         makeRequestWithTokens(10),
			wantReject:      true,
		},
		{
			name:            "missing PrefixCacheMatchInfo attribute forwards",
			nonCachedTokens: 5,
			headers:         preferIfAvailable,
			result:          resultWithEndpoint(endpointNoAttr),
			request:         makeRequestWithTokens(10),
			wantReject:      false,
		},
		{
			name:            "wrong-type attribute forwards",
			nonCachedTokens: 5,
			headers:         preferIfAvailable,
			result:          resultWithEndpoint(endpointWrongType),
			request:         makeRequestWithTokens(10),
			wantReject:      false,
		},
		{
			name:            "non-cached suffix below threshold forwards",
			nonCachedTokens: 5,
			headers:         preferIfAvailable,
			result:          resultWithEndpoint(makeTestEndpoint(8)),
			request:         makeRequestWithTokens(10),
			wantReject:      false,
		},
		{
			name:            "non-cached suffix equals threshold rejects",
			nonCachedTokens: 5,
			headers:         preferIfAvailable,
			result:          resultWithEndpoint(makeTestEndpoint(5)),
			request:         makeRequestWithTokens(10),
			wantReject:      true,
		},
		{
			name:            "non-cached suffix above threshold rejects",
			nonCachedTokens: 3,
			headers:         preferIfAvailable,
			result:          resultWithEndpoint(makeTestEndpoint(2)),
			request:         makeRequestWithTokens(10),
			wantReject:      true,
		},
		{
			name:            "zero blocks matched rejects",
			nonCachedTokens: 5,
			headers:         preferIfAvailable,
			result:          resultWithEndpoint(makeTestEndpoint(0)),
			request:         makeRequestWithTokens(10),
			wantReject:      true,
		},
		{
			name:            "no TokenizedPrompt: fails soft, forwards",
			nonCachedTokens: 5,
			headers:         preferIfAvailable,
			result:          resultWithEndpoint(makeTestEndpoint(0)),
			request:         completionsRequestWithPrompt(fwkrequest.Prompt{}),
			wantReject:      false,
		},
		{
			name:            "input below promptTokens forwards (short-prompt shortcut)",
			nonCachedTokens: 5,
			promptTokens:    100,
			headers:         preferIfAvailable,
			result:          resultWithEndpoint(makeTestEndpoint(0)),
			request:         makeRequestWithTokens(10),
			wantReject:      false,
		},
		{
			name:            "input at or above promptTokens still rejects on cache miss",
			nonCachedTokens: 5,
			promptTokens:    10,
			headers:         preferIfAvailable,
			result:          resultWithEndpoint(makeTestEndpoint(0)),
			request:         makeRequestWithTokens(10),
			wantReject:      true,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			decider, err := NewPrefixBasedPDDecider(PrefixBasedPDDeciderConfig{
				NonCachedTokens: tt.nonCachedTokens,
				PromptTokens:    tt.promptTokens,
			})
			require.NoError(t, err)

			req := withHeaders(tt.request, tt.headers)
			require.NoError(t, decider.PreRequest(ctx, req, tt.result))
			assert.Equal(t, tt.wantReject, markedCacheMiss(req))
		})
	}
}

// TestPreRequest_UsesUnweightedCachedBlockCount is the PreRequest twin of
// TestDisaggregate_UsesUnweightedCachedBlockCount and pins the same #1047
// invariant: a RAM-cached prefix (unweighted count 240, tier-weighted score
// 192) must be seen as covering the prompt so the gate forwards it. If the
// gate ever reverts to reading MatchBlocks() it would misroute to 412.
func TestPreRequest_UsesUnweightedCachedBlockCount(t *testing.T) {
	ctx := utils.NewTestContext(t)

	const (
		blockSize        = 16
		inputTokens      = 4096
		totalBlocks      = inputTokens / blockSize // 256
		cachedBlocks     = 240                     // contiguous hit (3840 tokens)
		ramWeightedScore = 192                     // int(240 * 0.8) as stored in matchBlocks
		nonCachedTokens  = 512
	)

	newEndpoint := func(info *attrprefix.PrefixCacheMatchInfo) scheduling.Endpoint {
		ep := makeTestEndpointBase()
		ep.Put(attrprefix.PrefixCacheMatchInfoDataKey, info)
		return ep
	}
	// Each scenario uses its own request: the decider memoizes its decision on
	// the request, and production only ever pairs one request with one endpoint.
	newRequest := func() *scheduling.InferenceRequest {
		return withHeaders(
			withTokens(completionsRequestWithPrompt(fwkrequest.Prompt{}), inputTokens),
			map[string]string{"prefer": "if-available"},
		)
	}

	decider, err := NewPrefixBasedPDDecider(PrefixBasedPDDeciderConfig{NonCachedTokens: nonCachedTokens})
	require.NoError(t, err)

	fixed := newEndpoint(attrprefix.NewPrefixCacheMatchInfo(ramWeightedScore, totalBlocks, blockSize).
		WithCachedBlockCount(cachedBlocks))
	fixedReq := newRequest()
	require.NoError(t, decider.PreRequest(ctx, fixedReq, resultWithEndpoint(fixed)))
	assert.False(t, markedCacheMiss(fixedReq),
		"RAM-cached prefix must forward when the unweighted cached-block count is used")

	weightedOnly := newEndpoint(attrprefix.NewPrefixCacheMatchInfo(ramWeightedScore, totalBlocks, blockSize))
	weightedReq := newRequest()
	require.NoError(t, decider.PreRequest(ctx, weightedReq, resultWithEndpoint(weightedOnly)))
	assert.True(t, markedCacheMiss(weightedReq), "the tier-weighted score alone undercounts cached blocks and misroutes")
}

// markedCacheMiss reports whether PreRequest marked req as a conditional-decode
// cache miss, which the director answers with 204.
func markedCacheMiss(req *scheduling.InferenceRequest) bool {
	decision, _ := req.GetAttribute(fwkrh.ConditionalDecodeHandledAttributeKey)
	return decision == fwkrh.ConditionalDecodeMiss
}

// TestNeedsRemotePrefill_MemoizesOnRequest pins the guarantee that PreRequest
// reuses the decision disaggregate made during scheduling: after disaggregate
// records "no remote prefill", PreRequest returns nil even against an endpoint
// whose cache state would otherwise trip the gate.
func TestNeedsRemotePrefill_MemoizesOnRequest(t *testing.T) {
	ctx := utils.NewTestContext(t)

	decider, err := NewPrefixBasedPDDecider(PrefixBasedPDDeciderConfig{NonCachedTokens: 5})
	require.NoError(t, err)

	req := withHeaders(makeRequestWithTokens(10), map[string]string{"prefer": "if-available"})

	// disaggregate against an endpoint whose non-cached suffix is under the
	// threshold: 10 - 8 = 2 < 5, so the memoized outcome is "no remote prefill".
	assert.False(t, decider.disaggregate(ctx, req, makeTestEndpoint(8)))

	// A follow-up PreRequest with an endpoint that would fail the gate on its
	// own (0 cached blocks → non-cached suffix 10 >= 5) must still forward,
	// proving PreRequest reused the memoized decision.
	require.NoError(t, decider.PreRequest(ctx, req, resultWithEndpoint(makeTestEndpoint(0))))
	assert.False(t, markedCacheMiss(req))
}

// TestPreRequest_ClaimsConditionalDecodeAttribute pins the contract with the
// director's default-deny check: whenever PreRequest sees a Prefer:if-available
// request it must mark ConditionalDecodeHandledAttributeKey so the director
// knows some plugin owned the header. Non-conditional-decode requests must
// leave the attribute unset.
func TestPreRequest_ClaimsConditionalDecodeAttribute(t *testing.T) {
	ctx := utils.NewTestContext(t)

	tests := []struct {
		name            string
		nonCachedTokens int
		headers         map[string]string
		wantClaim       bool
	}{
		{
			name:            "conditional-decode request is claimed even when gate is disabled",
			nonCachedTokens: 0,
			headers:         map[string]string{"prefer": "if-available"},
			wantClaim:       true,
		},
		{
			name:            "conditional-decode request is claimed when gate is enabled",
			nonCachedTokens: 5,
			headers:         map[string]string{"prefer": "if-available"},
			wantClaim:       true,
		},
		{
			name:            "non-conditional-decode request is not claimed",
			nonCachedTokens: 5,
			headers:         map[string]string{"prefer": "return=minimal"},
			wantClaim:       false,
		},
		{
			name:            "request without Prefer header is not claimed",
			nonCachedTokens: 5,
			headers:         nil,
			wantClaim:       false,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			decider, err := NewPrefixBasedPDDecider(PrefixBasedPDDeciderConfig{NonCachedTokens: tt.nonCachedTokens})
			require.NoError(t, err)

			req := withHeaders(makeRequestWithTokens(10), tt.headers)
			_ = decider.PreRequest(ctx, req, resultWithEndpoint(makeTestEndpoint(10)))

			_, claimed := req.GetAttribute(fwkrh.ConditionalDecodeHandledAttributeKey)
			assert.Equal(t, tt.wantClaim, claimed)
		})
	}
}
