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
	"context"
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

// withEstimate returns a copy of req whose TokenizedRequest is the estimate
// backend's output for the same body. Produce hashes that output on the
// estimate path.
func withEstimate(t *testing.T, req *fwksched.InferenceRequest) *fwksched.InferenceRequest {
	t.Helper()
	estimated, err := tokenproducer.EstimatePromptTokens(context.Background(), req.Body)
	require.NoError(t, err)
	body := *req.Body
	body.TokenizedRequest = estimated
	clone := *req
	clone.Body = &body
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
	p, err := newDataProducer(context.Background(), ApproxPrefixCachePluginType, cfg, testHandle())
	require.NoError(t, err)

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
			require.NoError(t, p.Produce(context.Background(), produced, endpoints))

			stored := int(p.lastBlockSize.Load())
			assert.Equal(t, 128, stored, "classification must reuse the autotuned block size")

			state, err := plugin.ReadPluginStateKey[*SchedulingContextState](p.PluginState(), produced.RequestID, plugin.StateKey(p.typedName.Name))
			require.NoError(t, err)
			got, _, err := p.classificationHashes(context.Background(), bare, stored)
			require.NoError(t, err)
			assert.Equal(t, state.PerPromptHashes, got)

			if tc.name == "long" {
				atConfig, _ := prefixhash.GetBlockHashesWithPromptTokens(context.Background(), produced, cfg.BlockSizeTokens, p.resolveMaxBlocks(cfg.BlockSizeTokens))
				assert.NotEqual(t, atConfig, got, "hashing at the configured block size must not match Produce")
			}
		})
	}
}

func TestClassifyBeforeProducePublishesNothing(t *testing.T) {
	p, err := newDataProducer(context.Background(), ApproxPrefixCachePluginType, classifyConfig(), testHandle())
	require.NoError(t, err)
	req := chatRequest("m", strings.Repeat("abcd", 5000), "")
	require.NoError(t, p.header.RequestHeader(context.Background(), req))
	_, ok := readClass(t, p, req)
	assert.False(t, ok)
}

func TestClassifyNotReadyUntilBlockSize(t *testing.T) {
	p, err := newDataProducer(context.Background(), ApproxPrefixCachePluginType, classifyConfig(), testHandle())
	require.NoError(t, err)
	require.NoError(t, p.recordTokenBackend(map[string]string{"backend": tokenproducer.BackendEstimate}))
	req := chatRequest("m", strings.Repeat("abcd", 5000), "")
	require.NoError(t, p.header.RequestHeader(context.Background(), req))
	class, ok := readClass(t, p, req)
	require.True(t, ok)
	assert.False(t, class.Ready)
	assert.False(t, class.Hit)
}

func TestClassifyHitUsesMaxPodAndCapsPartialBlock(t *testing.T) {
	p, err := newDataProducer(context.Background(), ApproxPrefixCachePluginType, classifyConfig(), testHandle())
	require.NoError(t, err)
	require.NoError(t, p.recordTokenBackend(map[string]string{"backend": tokenproducer.BackendEstimate}))

	text := strings.Repeat("abcd", 5000)
	bare := chatRequest("m", text, "s")
	produced := withEstimate(t, bare)
	endpoint := fwksched.NewEndpoint(
		&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod-hit"}},
		fwkdl.NewMetrics(), fwkdl.NewAttributes(),
	)
	require.NoError(t, p.Produce(context.Background(), produced, []fwksched.Endpoint{endpoint}))
	state, err := plugin.ReadPluginStateKey[*SchedulingContextState](p.PluginState(), produced.RequestID, plugin.StateKey(p.typedName.Name))
	require.NoError(t, err)
	require.NoError(t, p.PreRequest(context.Background(), produced, &fwksched.SchedulingResult{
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
	require.NoError(t, p.header.RequestHeader(context.Background(), next))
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
	p, err := newDataProducer(context.Background(), ApproxPrefixCachePluginType, classifyConfig(), testHandle())
	require.NoError(t, err)
	require.NoError(t, p.recordTokenBackend(map[string]string{"backend": tokenproducer.BackendEstimate}))
	endpoint := fwksched.NewEndpoint(
		&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod-miss"}},
		fwkdl.NewMetrics(), fwkdl.NewAttributes(),
	)
	admitted := withEstimate(t, chatRequest("m", strings.Repeat("aaaa", 5000), ""))
	require.NoError(t, p.Produce(context.Background(), admitted, []fwksched.Endpoint{endpoint}))
	require.NoError(t, p.PreRequest(context.Background(), admitted, &fwksched.SchedulingResult{
		PrimaryProfileName: "default",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"default": {TargetEndpoints: []fwksched.Endpoint{endpoint}},
		},
	}))
	p.wg.Wait()

	other := chatRequest("m", strings.Repeat("bbbb", 5000), "")
	require.NoError(t, p.header.RequestHeader(context.Background(), other))
	class, ok := readClass(t, p, other)
	require.True(t, ok)
	assert.True(t, class.Ready)
	assert.False(t, class.Hit)
	assert.Zero(t, class.MatchedBlocks)
}

func TestClassifySkipsNonEstimateBackend(t *testing.T) {
	p, err := newDataProducer(context.Background(), ApproxPrefixCachePluginType, classifyConfig(), testHandle())
	require.NoError(t, err)
	endpoint := fwksched.NewEndpoint(
		&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod-real"}},
		fwkdl.NewMetrics(), fwkdl.NewAttributes(),
	)
	require.NoError(t, p.recordTokenBackend(map[string]string{"backend": tokenproducer.BackendVLLM}))
	produced := withEstimate(t, chatRequest("m", strings.Repeat("abcd", 5000), ""))
	require.NoError(t, p.Produce(context.Background(), produced, []fwksched.Endpoint{endpoint}))
	assert.False(t, p.estimateTokens.Load())

	next := chatRequest("m", strings.Repeat("abcd", 5000), "")
	require.NoError(t, p.header.RequestHeader(context.Background(), next))
	_, ok := readClass(t, p, next)
	assert.False(t, ok)
}

func TestClassifyDisabledLeavesSchedulingUntouched(t *testing.T) {
	cfg := classifyConfig()
	cfg.Classify = false
	p, err := newDataProducer(context.Background(), ApproxPrefixCachePluginType, cfg, testHandle())
	require.NoError(t, err)
	endpoint := fwksched.NewEndpoint(
		&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod-off"}},
		fwkdl.NewMetrics(), fwkdl.NewAttributes(),
	)
	produced := withEstimate(t, chatRequest("m", "hello", ""))
	require.NoError(t, p.Produce(context.Background(), produced, []fwksched.Endpoint{endpoint}))
	assert.Zero(t, p.lastBlockSize.Load())
	assert.False(t, p.estimateTokens.Load())
	_, published := p.Produces()[p.classKey]
	assert.False(t, published)
	assert.Nil(t, p.header)
}

func TestClassifyRereadsIndexOnEachRead(t *testing.T) {
	p, err := newDataProducer(context.Background(), ApproxPrefixCachePluginType, classifyConfig(), testHandle())
	require.NoError(t, err)
	require.NoError(t, p.recordTokenBackend(map[string]string{"backend": tokenproducer.BackendEstimate}))
	p.lastBlockSize.Store(64)

	req := chatRequest("m", strings.Repeat("abcd", 5000), "s")
	hashes, tokens, err := p.classificationHashes(context.Background(), req, 64)
	require.NoError(t, err)
	require.NotEmpty(t, hashes)

	require.NoError(t, p.header.RequestHeader(context.Background(), req))
	before, ok := readClass(t, p, req)
	require.True(t, ok)
	assert.True(t, before.Ready)
	assert.Zero(t, before.MatchedBlocks)

	p.indexerInst.Add(hashes[0], server{ServerID: ServerID{Name: "pod-later"}})
	after, ok := readClass(t, p, req)
	require.True(t, ok)
	assert.Equal(t, len(hashes[0]), after.MatchedBlocks)
	assert.Equal(t, tokens[0], after.MatchedTokens)
	assert.True(t, after.Hit)
}

func TestClassifyAttributeSurvivesRequestHeaderScope(t *testing.T) {
	p, err := newDataProducer(context.Background(), ApproxPrefixCachePluginType, classifyConfig(), testHandle())
	require.NoError(t, err)
	require.NoError(t, p.recordTokenBackend(map[string]string{"backend": tokenproducer.BackendEstimate}))
	p.lastBlockSize.Store(64)

	req := chatRequest("m", "hello", "")
	scoped, violations := datalayer.ScopeRequest(logr.Discard(), fwkrh.RequestHeaderExtensionPoint, p.header, req)
	require.NoError(t, p.header.RequestHeader(context.Background(), scoped))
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
	p, err := newDataProducer(context.Background(), ApproxPrefixCachePluginType, classifyConfig(), testHandle())
	require.NoError(t, err)
	require.NotNil(t, p.header)

	_, err = datalayer.ValidateAndOrderDataDependencies([]plugin.Plugin{tokenPromptProducer{}, p, p.header})
	require.NoError(t, err)
}

func TestClassifyFactoryThresholds(t *testing.T) {
	ok, err := ApproxPrefixCacheFactory(ApproxPrefixCachePluginType, json.NewDecoder(strings.NewReader(
		`{"autoTune":false,"blockSizeTokens":64,"classify":true}`)), testHandle())
	require.NoError(t, err)
	p := ok.(*dataProducer)
	assert.Equal(t, defaultHitMatchRatio, p.hitMatchRatio)
	assert.Equal(t, defaultMinMatchedTokens, p.minMatchedTokens)
	require.NotNil(t, p.header)
	_, published := p.header.Produces()[p.classKey]
	assert.True(t, published)

	_, err = ApproxPrefixCacheFactory(ApproxPrefixCachePluginType, json.NewDecoder(strings.NewReader(
		`{"autoTune":false,"blockSizeTokens":64,"classify":true,"hitMatchRatio":1.5}`)), testHandle())
	assert.Error(t, err)

	_, err = ApproxPrefixCacheFactory(ApproxPrefixCachePluginType, json.NewDecoder(strings.NewReader(
		`{"autoTune":false,"blockSizeTokens":64,"classify":true,"minMatchedTokens":-1}`)), testHandle())
	assert.Error(t, err)
}
