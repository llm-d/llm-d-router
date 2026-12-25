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

package approximateprefix

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/go-logr/logr"
	"github.com/google/uuid"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	k8stypes "k8s.io/apimachinery/pkg/types"

	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"

	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/prefixhash"
	tokenproducer "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/tokenizer"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
)

func classifyConfig() config {
	return config{
		AutoTune:               false,
		BlockSizeTokens:        64,
		MaxPrefixTokensToMatch: defaultMaxPrefixTokens,
		LRUCapacityPerServer:   defaultLRUCapacityPerServer,
		Classify:               true,
	}
}

func chatRequest(model, text, salt string) *fwksched.InferenceRequest {
	return &fwksched.InferenceRequest{
		RequestID:   uuid.NewString(),
		TargetModel: model,
		Body: &fwkrequest.InferenceRequestBody{
			ChatCompletions: &fwkrequest.ChatCompletionsRequest{
				Messages:  []fwkrequest.Message{{Role: "user", Content: fwkrequest.Content{Raw: text}}},
				CacheSalt: salt,
			},
		},
	}
}

// estimateProducer returns a default token-producer, which uses the estimate
// backend.
func estimateProducer(tb testing.TB, handle plugin.Handle) *tokenproducer.Plugin {
	tb.Helper()
	tp, err := tokenproducer.PluginFactory(tokenproducer.PluginType, nil, handle)
	require.NoError(tb, err)
	return tp.(*tokenproducer.Plugin)
}

// classifyHandle returns a test handle holding the token-producer that
// classification resolves at startup.
func classifyHandle(tb testing.TB) plugin.Handle {
	tb.Helper()
	handle := testHandle()
	handle.AddPlugin(tokenproducer.PluginType, estimateProducer(tb, handle))
	return handle
}

// withEstimate returns a copy of req carrying the TokenizedRequest the
// token-producer attaches to it. Produce hashes that output on the estimate
// path.
func withEstimate(t *testing.T, req *fwksched.InferenceRequest) *fwksched.InferenceRequest {
	t.Helper()
	body := *req.Body
	clone := *req
	clone.Body = &body
	require.NoError(t, estimateProducer(t, testHandle()).Produce(t.Context(), &clone, nil))
	require.NotNil(t, clone.Body.TokenizedRequest)
	return &clone
}

func readClass(t *testing.T, p *dataProducer, req *fwksched.InferenceRequest) (CacheClass, bool) {
	t.Helper()
	return fwksched.ReadRequestAttribute[CacheClass](req, p.classKey)
}

func TestClassificationHashesMatchProduce(t *testing.T) {
	// Autotune reports 128 while the configured block size is 64. Classification
	// must hash at the size Produce used, or the two hash lists diverge.
	cfg := classifyConfig()
	cfg.AutoTune = true
	cfg.BlockSizeTokens = 64
	p, err := newDataProducer(t.Context(), ApproxPrefixCachePluginType, cfg, classifyHandle(t))
	require.NoError(t, err)
	require.NoError(t, p.recordTokenBackend(map[string]string{"backend": tokenproducer.BackendEstimate}))

	endpoint := fwksched.NewEndpoint(
		&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod-hash"}},
		&fwkdl.Metrics{CacheBlockSize: 128, CacheNumBlocks: 1000},
		fwkdl.NewAttributes(),
	)
	endpoints := []fwksched.Endpoint{endpoint}

	cases := []struct {
		name  string
		text  string
		salt  string
		model string
	}{
		{name: "short", text: "hello", model: "model-a"},
		{name: "salted", text: "hello", salt: "tenant-a", model: "model-a"},
		{name: "long", text: strings.Repeat("abcd", 5000), salt: "tenant-b", model: "model-b"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			bare := chatRequest(tc.model, tc.text, tc.salt)
			produced := withEstimate(t, bare)
			require.NoError(t, p.Produce(t.Context(), produced, endpoints))

			stored := int(p.lastBlockSize.Load())
			assert.Equal(t, 128, stored, "classification must reuse the autotuned block size")

			state, err := plugin.ReadPluginStateKey[*SchedulingContextState](p.PluginState(), produced.RequestID, plugin.StateKey(p.typedName.Name))
			require.NoError(t, err)
			got, _, err := p.classificationHashes(t.Context(), p.estimator.Load(), bare, stored)
			require.NoError(t, err)
			assert.Equal(t, state.PerPromptHashes, got)

			if tc.name == "long" {
				atConfig, _ := prefixhash.GetBlockHashesWithPromptTokens(t.Context(), produced, cfg.BlockSizeTokens, p.resolveMaxBlocks(cfg.BlockSizeTokens))
				assert.NotEqual(t, atConfig, got, "hashing at the configured block size must not match Produce")
			}
		})
	}
}

func TestClassificationHashesFollowRequestHeaders(t *testing.T) {
	p, err := newDataProducer(t.Context(), ApproxPrefixCachePluginType, classifyConfig(), classifyHandle(t))
	require.NoError(t, err)
	require.NoError(t, p.recordTokenBackend(map[string]string{"backend": tokenproducer.BackendEstimate}))
	endpoint := fwksched.NewEndpoint(
		&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod-video"}},
		fwkdl.NewMetrics(), fwkdl.NewAttributes(),
	)

	bare := &fwksched.InferenceRequest{
		RequestID:   uuid.NewString(),
		TargetModel: "m",
		Headers:     map[string]string{metadata.VideoDurationHeaderKey: "30"},
		Body: &fwkrequest.InferenceRequestBody{ChatCompletions: &fwkrequest.ChatCompletionsRequest{
			Messages: []fwkrequest.Message{{Role: "user", Content: fwkrequest.Content{Structured: []fwkrequest.ContentBlock{
				{Type: "video_url", VideoURL: fwkrequest.VideoBlock{URL: "https://example.com/clip.mp4"}},
			}}}},
		}},
	}
	produced := withEstimate(t, bare)
	require.NoError(t, p.Produce(t.Context(), produced, []fwksched.Endpoint{endpoint}))
	state, err := plugin.ReadPluginStateKey[*SchedulingContextState](p.PluginState(), produced.RequestID, plugin.StateKey(p.typedName.Name))
	require.NoError(t, err)

	got, _, err := p.classificationHashes(t.Context(), p.estimator.Load(), bare, 64)
	require.NoError(t, err)
	assert.Equal(t, state.PerPromptHashes, got)

	headerless := *bare
	headerless.Headers = nil
	withoutHeader, _, err := p.classificationHashes(t.Context(), p.estimator.Load(), &headerless, 64)
	require.NoError(t, err)
	assert.NotEqual(t, got, withoutHeader, "the video duration header must change the estimate")
}

func TestClassificationCapMatchesProduce(t *testing.T) {
	cfg := classifyConfig()
	cfg.MaxPrefixTokensToMatch = 4 * 64
	p, err := newDataProducer(t.Context(), ApproxPrefixCachePluginType, cfg, classifyHandle(t))
	require.NoError(t, err)
	require.NoError(t, p.recordTokenBackend(map[string]string{"backend": tokenproducer.BackendEstimate}))
	endpoint := fwksched.NewEndpoint(
		&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod-cap"}},
		fwkdl.NewMetrics(), fwkdl.NewAttributes(),
	)

	bare := chatRequest("m", strings.Repeat("abcd", 5000), "s")
	produced := withEstimate(t, bare)
	require.NoError(t, p.Produce(t.Context(), produced, []fwksched.Endpoint{endpoint}))
	state, err := plugin.ReadPluginStateKey[*SchedulingContextState](p.PluginState(), produced.RequestID, plugin.StateKey(p.typedName.Name))
	require.NoError(t, err)

	got, promptTokens, err := p.classificationHashes(t.Context(), p.estimator.Load(), bare, 64)
	require.NoError(t, err)
	assert.Equal(t, state.PerPromptHashes, got)
	require.Len(t, got, 1)
	assert.Len(t, got[0], 4)
	assert.Equal(t, []int{produced.Body.TokenizedRequest.TokenCount()}, promptTokens, "the cap must not shorten the reported prompt length")
}

func TestClassifyWithoutTokenProducerPublishesNothing(t *testing.T) {
	p, err := newDataProducer(t.Context(), ApproxPrefixCachePluginType, classifyConfig(), testHandle())
	require.NoError(t, err)
	require.NoError(t, p.recordTokenBackend(map[string]string{"backend": tokenproducer.BackendEstimate}))
	p.lastBlockSize.Store(64)
	assert.Nil(t, p.estimator.Load())

	req := chatRequest("m", strings.Repeat("abcd", 5000), "")
	require.NoError(t, p.header.RequestHeader(t.Context(), req))
	_, ok := readClass(t, p, req)
	assert.False(t, ok)
}

func TestClassifyBeforeProducePublishesNothing(t *testing.T) {
	p, err := newDataProducer(t.Context(), ApproxPrefixCachePluginType, classifyConfig(), classifyHandle(t))
	require.NoError(t, err)
	req := chatRequest("m", strings.Repeat("abcd", 5000), "")
	require.NoError(t, p.header.RequestHeader(t.Context(), req))
	_, ok := readClass(t, p, req)
	assert.False(t, ok)
}

func TestClassifyNotReadyUntilBlockSize(t *testing.T) {
	p, err := newDataProducer(t.Context(), ApproxPrefixCachePluginType, classifyConfig(), classifyHandle(t))
	require.NoError(t, err)
	require.NoError(t, p.recordTokenBackend(map[string]string{"backend": tokenproducer.BackendEstimate}))
	req := chatRequest("m", strings.Repeat("abcd", 5000), "")
	require.NoError(t, p.header.RequestHeader(t.Context(), req))
	class, ok := readClass(t, p, req)
	require.True(t, ok)
	assert.False(t, class.Ready)
	assert.False(t, class.Hit)
}

func TestClassifyHitUsesMaxPodAndCapsPartialBlock(t *testing.T) {
	p, err := newDataProducer(t.Context(), ApproxPrefixCachePluginType, classifyConfig(), classifyHandle(t))
	require.NoError(t, err)
	require.NoError(t, p.recordTokenBackend(map[string]string{"backend": tokenproducer.BackendEstimate}))

	text := strings.Repeat("abcd", 5000)
	bare := chatRequest("m", text, "s")
	produced := withEstimate(t, bare)
	endpoint := fwksched.NewEndpoint(
		&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod-hit"}},
		fwkdl.NewMetrics(), fwkdl.NewAttributes(),
	)
	require.NoError(t, p.Produce(t.Context(), produced, []fwksched.Endpoint{endpoint}))
	state, err := plugin.ReadPluginStateKey[*SchedulingContextState](p.PluginState(), produced.RequestID, plugin.StateKey(p.typedName.Name))
	require.NoError(t, err)
	require.NoError(t, p.PreRequest(t.Context(), produced, &fwksched.SchedulingResult{
		PrimaryProfileName: "default",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"default": {TargetEndpoints: []fwksched.Endpoint{endpoint}},
		},
	}))
	p.wg.Wait()
	require.NotEmpty(t, state.PerPromptHashes)
	full := state.PerPromptHashes[0]
	require.Greater(t, len(full), 2)

	shortPod := ServerID{Name: "pod-short"}
	longPod := ServerID(endpoint.GetMetadata().ID)
	p.indexerInst.Add(full[:2], server{ServerID: shortPod})

	next := chatRequest("m", text, "s")
	require.NoError(t, p.header.RequestHeader(t.Context(), next))
	class, ok := readClass(t, p, next)
	require.True(t, ok)
	assert.True(t, class.Ready)
	assert.True(t, class.Hit)
	assert.Equal(t, len(full), class.MatchedBlocks)
	assert.Equal(t, len(full), class.TotalBlocks)
	promptTokens := produced.Body.TokenizedRequest.TokenCount()
	blockSize := int(p.lastBlockSize.Load())
	require.NotZero(t, promptTokens%blockSize, "prompt length must exercise the partial-block cap")
	assert.Equal(t, promptTokens, class.MatchedTokens)
	assert.Equal(t, promptTokens, class.PromptTokens)
	assert.Less(t, class.MatchedTokens, class.MatchedBlocks*blockSize)
	assert.Contains(t, p.indexerInst.Pods(), shortPod)
	assert.Contains(t, p.indexerInst.Pods(), longPod)
}

func TestClassifyMissOnUnrelatedPrompt(t *testing.T) {
	p, err := newDataProducer(t.Context(), ApproxPrefixCachePluginType, classifyConfig(), classifyHandle(t))
	require.NoError(t, err)
	require.NoError(t, p.recordTokenBackend(map[string]string{"backend": tokenproducer.BackendEstimate}))
	endpoint := fwksched.NewEndpoint(
		&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod-miss"}},
		fwkdl.NewMetrics(), fwkdl.NewAttributes(),
	)
	admitted := withEstimate(t, chatRequest("m", strings.Repeat("aaaa", 5000), ""))
	require.NoError(t, p.Produce(t.Context(), admitted, []fwksched.Endpoint{endpoint}))
	require.NoError(t, p.PreRequest(t.Context(), admitted, &fwksched.SchedulingResult{
		PrimaryProfileName: "default",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"default": {TargetEndpoints: []fwksched.Endpoint{endpoint}},
		},
	}))
	p.wg.Wait()

	other := chatRequest("m", strings.Repeat("bbbb", 5000), "")
	require.NoError(t, p.header.RequestHeader(t.Context(), other))
	class, ok := readClass(t, p, other)
	require.True(t, ok)
	assert.True(t, class.Ready)
	assert.False(t, class.Hit)
	assert.Zero(t, class.MatchedBlocks)
}

func TestClassifySkipsNonEstimateBackend(t *testing.T) {
	p, err := newDataProducer(t.Context(), ApproxPrefixCachePluginType, classifyConfig(), classifyHandle(t))
	require.NoError(t, err)
	endpoint := fwksched.NewEndpoint(
		&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod-real"}},
		fwkdl.NewMetrics(), fwkdl.NewAttributes(),
	)
	require.NoError(t, p.recordTokenBackend(map[string]string{"backend": tokenproducer.BackendVLLM}))
	produced := withEstimate(t, chatRequest("m", strings.Repeat("abcd", 5000), ""))
	require.NoError(t, p.Produce(t.Context(), produced, []fwksched.Endpoint{endpoint}))
	assert.False(t, p.estimateTokens.Load())

	next := chatRequest("m", strings.Repeat("abcd", 5000), "")
	require.NoError(t, p.header.RequestHeader(t.Context(), next))
	_, ok := readClass(t, p, next)
	assert.False(t, ok)
}

func TestClassifyDisabledLeavesSchedulingUntouched(t *testing.T) {
	cfg := classifyConfig()
	cfg.Classify = false
	p, err := newDataProducer(t.Context(), ApproxPrefixCachePluginType, cfg, classifyHandle(t))
	require.NoError(t, err)
	endpoint := fwksched.NewEndpoint(
		&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod-off"}},
		fwkdl.NewMetrics(), fwkdl.NewAttributes(),
	)
	produced := withEstimate(t, chatRequest("m", "hello", ""))
	require.NoError(t, p.Produce(t.Context(), produced, []fwksched.Endpoint{endpoint}))
	assert.Zero(t, p.lastBlockSize.Load())
	assert.False(t, p.estimateTokens.Load())
	_, published := p.Produces()[p.classKey]
	assert.False(t, published)
	assert.Nil(t, p.header)
}

func TestClassifyRereadsIndexOnEachRead(t *testing.T) {
	p, err := newDataProducer(t.Context(), ApproxPrefixCachePluginType, classifyConfig(), classifyHandle(t))
	require.NoError(t, err)
	require.NoError(t, p.recordTokenBackend(map[string]string{"backend": tokenproducer.BackendEstimate}))
	p.lastBlockSize.Store(64)

	req := chatRequest("m", strings.Repeat("abcd", 5000), "s")
	hashes, tokens, err := p.classificationHashes(t.Context(), p.estimator.Load(), req, 64)
	require.NoError(t, err)
	require.NotEmpty(t, hashes)

	require.NoError(t, p.header.RequestHeader(t.Context(), req))
	before, ok := readClass(t, p, req)
	require.True(t, ok)
	assert.True(t, before.Ready)
	assert.Zero(t, before.MatchedBlocks)

	pod := ServerID{Name: "pod-later"}
	p.indexerInst.Add(hashes[0], server{ServerID: pod})
	after, ok := readClass(t, p, req)
	require.True(t, ok)
	assert.Equal(t, len(hashes[0]), after.MatchedBlocks)
	assert.Equal(t, tokens[0], after.MatchedTokens)
	assert.True(t, after.Hit)

	p.indexerInst.Remove(hashes[0], pod)
	removed, ok := readClass(t, p, req)
	require.True(t, ok)
	assert.Zero(t, removed.MatchedBlocks, "a removal must invalidate the cached class")

	p.indexerInst.Add(hashes[0], server{ServerID: pod})
	readded, ok := readClass(t, p, req)
	require.True(t, ok)
	assert.Equal(t, len(hashes[0]), readded.MatchedBlocks)
	p.indexerInst.RemovePod(pod)
	gone, ok := readClass(t, p, req)
	require.True(t, ok)
	assert.Zero(t, gone.MatchedBlocks, "removing the pod must invalidate the cached class")
}

func TestIndexerVersionTracksMembership(t *testing.T) {
	idx := newIndexer(t.Context(), 4, "test", ApproxPrefixCachePluginType)
	pod := server{ServerID: ServerID{Name: "pod"}}
	start := idx.Version()

	idx.Add([]blockHash{1, 2}, pod)
	inserted := idx.Version()
	assert.Greater(t, inserted, start)

	idx.Add([]blockHash{1, 2}, pod)
	assert.Equal(t, inserted, idx.Version(), "a refresh keeps membership and the version")

	idx.Add([]blockHash{3, 4, 5}, pod)
	evicted := idx.Version()
	assert.Greater(t, evicted, inserted)

	idx.Remove([]blockHash{3}, pod.ServerID)
	assert.Greater(t, idx.Version(), evicted)
}

func TestClassifyAttributeSurvivesRequestHeaderScope(t *testing.T) {
	p, err := newDataProducer(t.Context(), ApproxPrefixCachePluginType, classifyConfig(), classifyHandle(t))
	require.NoError(t, err)
	require.NoError(t, p.recordTokenBackend(map[string]string{"backend": tokenproducer.BackendEstimate}))
	p.lastBlockSize.Store(64)

	req := chatRequest("m", "hello", "")
	scoped, violations := datalayer.ScopeRequest(logr.Discard(), fwkrh.RequestHeaderExtensionPoint, p.header, req)
	require.NoError(t, p.header.RequestHeader(t.Context(), scoped))
	require.NoError(t, violations.Write())

	class, ok := readClass(t, p, req)
	require.True(t, ok, "the class key must be declared in Produces or the director drops the write")
	assert.True(t, class.Ready)
}

type tokenPromptProducer struct{}

func (tokenPromptProducer) TypedName() plugin.TypedName {
	return plugin.TypedName{Type: tokenproducer.PluginType, Name: tokenproducer.PluginType}
}

func (tokenPromptProducer) Produces() map[plugin.DataKey]any {
	return map[plugin.DataKey]any{tokenproducer.TokenizedPromptDataKey: plugin.ProducedData{
		Type:       fwkrequest.TokenizedRequest{},
		Attributes: map[string]string{"backend": tokenproducer.BackendEstimate},
	}}
}

func TestClassifyHeaderStaysAheadOfTokenProducer(t *testing.T) {
	p, err := newDataProducer(t.Context(), ApproxPrefixCachePluginType, classifyConfig(), classifyHandle(t))
	require.NoError(t, err)
	require.NotNil(t, p.header)

	_, err = datalayer.ValidateAndOrderDataDependencies([]plugin.Plugin{tokenPromptProducer{}, p, p.header})
	require.NoError(t, err)
}

func TestClassifyFactoryThresholds(t *testing.T) {
	ok, err := ApproxPrefixCacheFactory(ApproxPrefixCachePluginType, json.NewDecoder(strings.NewReader(
		`{"autoTune":false,"blockSizeTokens":64,"classify":true}`)), classifyHandle(t))
	require.NoError(t, err)
	p := ok.(*dataProducer)
	assert.Equal(t, defaultHitMatchRatio, p.hitMatchRatio)
	assert.Equal(t, defaultMinMatchedTokens, p.minMatchedTokens)
	require.NotNil(t, p.header)
	_, published := p.header.Produces()[p.classKey]
	assert.True(t, published)

	_, err = ApproxPrefixCacheFactory(ApproxPrefixCachePluginType, json.NewDecoder(strings.NewReader(
		`{"autoTune":false,"blockSizeTokens":64,"classify":true,"hitMatchRatio":1.5}`)), classifyHandle(t))
	assert.Error(t, err)

	_, err = ApproxPrefixCacheFactory(ApproxPrefixCachePluginType, json.NewDecoder(strings.NewReader(
		`{"autoTune":false,"blockSizeTokens":64,"classify":true,"minMatchedTokens":-1}`)), classifyHandle(t))
	assert.Error(t, err)
}
