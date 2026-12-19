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
	"cmp"
	"context"
	"encoding/json"
	"sync"
	"sync/atomic"
	"testing"
	"testing/synctest"

	"github.com/google/uuid"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	k8stypes "k8s.io/apimachinery/pkg/types"

	eppdatalayer "github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/prefixhash"
	tokenproducer "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/tokenizer"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
)

const (
	contBlockSize  = 4
	contPrompt     = "The quick brown fox jumps over the lazy dog. " // 45 bytes, not 4-aligned
	contCompletion = "It was a sunny afternoon in the park."
)

// completionsRequest returns a /v1/completions request tokenized the way the
// estimate backend tokenizes a single string prompt.
func completionsRequest(prompt string) *fwksched.InferenceRequest {
	return &fwksched.InferenceRequest{
		RequestID:   uuid.NewString(),
		TargetModel: "m",
		Body: &fwkrequest.InferenceRequestBody{
			Completions:      &fwkrequest.CompletionsRequest{Prompt: fwkrequest.Prompt{Raw: prompt}},
			TokenizedRequest: &fwkrequest.TokenizedRequest{Prompts: []fwkrequest.PromptTokens{{TokenIDs: tokenproducer.PackBytes([]byte(prompt))}}},
		},
	}
}

type continuationFixture struct {
	p               *dataProducer
	decode, prefill fwksched.Endpoint
	// other is an endpoint the decode profile can pick after decode.
	other fwksched.Endpoint
}

// newContinuationFixture validates the producer's dependencies against a
// token-producer built from tokenProducerConfig, as startup does. An empty
// tokenProducerConfig skips validation.
func newContinuationFixture(t *testing.T, tokenProducerConfig string) *continuationFixture {
	t.Helper()
	return newContinuationFixtureWithCapacity(t, tokenProducerConfig, defaultLRUCapacityPerServer)
}

func newContinuationFixtureWithCapacity(t *testing.T, tokenProducerConfig string, lruCapacity int) *continuationFixture {
	t.Helper()
	return newContinuationFixtureWithParams(t, tokenProducerConfig, lruCapacity, `{"indexCompletions":true}`, testHandle())
}

// newContinuationFixtureWithParams decodes params onto the fixture's base
// config with the strict decoder the plugin factory uses.
func newContinuationFixtureWithParams(t *testing.T, tokenProducerConfig string, lruCapacity int, params string, handle plugin.Handle) *continuationFixture {
	t.Helper()
	disableMinBlockSizeClamp(t)
	cfg := config{
		BlockSizeTokens:        contBlockSize,
		MaxPrefixBlocksToMatch: defaultMaxPrefixBlocks,
		LRUCapacityPerServer:   lruCapacity,
	}
	require.NoError(t, plugin.StrictDecoder(json.RawMessage(params)).Decode(&cfg))
	p, err := newDataProducer(context.Background(), ApproxPrefixCachePluginType, cfg, handle)
	require.NoError(t, err)
	if tokenProducerConfig != "" {
		tp, err := tokenproducer.PluginFactory(tokenproducer.PluginType, plugin.StrictDecoder(json.RawMessage(tokenProducerConfig)), handle)
		require.NoError(t, err)
		reg, err := fwkdl.BuildRegistry([]plugin.Plugin{tp, p})
		require.NoError(t, err)
		require.NoError(t, reg.ValidateConsumer(p))
	}
	endpoint := func(name, address string) fwksched.Endpoint {
		return fwksched.NewEndpoint(&fwkdl.EndpointMetadata{
			ID:      k8stypes.NamespacedName{Name: name, Namespace: "default"},
			Address: address,
			Port:    "8000",
		}, fwkdl.NewMetrics(), fwkdl.NewAttributes())
	}
	return &continuationFixture{
		p:       p,
		decode:  endpoint("decode", "10.0.0.1"),
		prefill: endpoint("prefill", "10.0.0.2"),
		other:   endpoint("other", "10.0.0.9"),
	}
}

// serve schedules req on the decode and prefill endpoints and ends its
// response with the given completion and termination cause.
func (f *continuationFixture) serve(t *testing.T, req *fwksched.InferenceRequest, completion *fwkrh.Completion, cause fwkrh.TerminationCause) {
	t.Helper()
	f.schedule(t, req)
	f.endStream(t, req, completion, cause)
}

// schedule runs Produce and PreRequest for req on the decode and prefill endpoints.
func (f *continuationFixture) schedule(t *testing.T, req *fwksched.InferenceRequest) {
	t.Helper()
	f.scheduleOn(t, req, f.decode)
}

// scheduleOn runs Produce and PreRequest for req with the decode profile
// picking decodePicks, in order, and the prefill profile picking prefill.
func (f *continuationFixture) scheduleOn(t *testing.T, req *fwksched.InferenceRequest, decodePicks ...fwksched.Endpoint) {
	t.Helper()
	ctx := context.Background()
	require.NoError(t, f.p.Produce(ctx, req, []fwksched.Endpoint{f.decode, f.prefill, f.other}))
	require.NoError(t, f.p.PreRequest(ctx, req, &fwksched.SchedulingResult{
		PrimaryProfileName: "decode",
		PrefillProfileName: "prefill",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"decode":  {TargetEndpoints: decodePicks},
			"prefill": {TargetEndpoints: []fwksched.Endpoint{f.prefill}},
		},
	}))
}

// endStream delivers the last response body chunk for req, after the stream
// has carried output, so a non-natural cause does not roll back the prompt.
func (f *continuationFixture) endStream(t *testing.T, req *fwksched.InferenceRequest, completion *fwkrh.Completion, cause fwkrh.TerminationCause) {
	t.Helper()
	f.endStreamWithMetadata(t, req, nil, completion, cause)
}

// endStreamWithMetadata is endStream with the response metadata the proxy reports.
func (f *continuationFixture) endStreamWithMetadata(t *testing.T, req *fwksched.InferenceRequest, reqMetadata map[string]any,
	completion *fwkrh.Completion, cause fwkrh.TerminationCause) {
	t.Helper()
	ctx := context.Background()
	f.p.ResponseBody(ctx, req, &fwkrh.Response{
		RequestID:        req.RequestID,
		ReqMetadata:      reqMetadata,
		EndOfStream:      true,
		TerminationCause: cause,
		Completion:       completion,
	}, f.decode.GetMetadata())
	f.p.wg.Wait()
	_, tracked := f.p.pluginState.LastAccessTime(req.RequestID)
	assert.False(t, tracked, "plugin state released at end of stream")
}

// nextTurn returns the matched blocks of the decode and prefill endpoints for
// a request whose prompt is contPrompt followed by contCompletion.
func (f *continuationFixture) nextTurn(t *testing.T) (decode, prefill int) {
	t.Helper()
	matched := f.nextTurnOn(t, f.decode, f.prefill)
	return matched[0], matched[1]
}

// nextTurnOn returns the matched blocks of each endpoint for a request whose
// prompt is contPrompt followed by contCompletion.
func (f *continuationFixture) nextTurnOn(t *testing.T, endpoints ...fwksched.Endpoint) []int {
	t.Helper()
	req := completionsRequest(contPrompt + contCompletion)
	require.NoError(t, f.p.Produce(context.Background(), req, endpoints))
	key := attrprefix.PrefixCacheMatchInfoDataKey.WithNonEmptyProducerName(ApproxPrefixCachePluginType)
	matched := make([]int, 0, len(endpoints))
	for _, ep := range endpoints {
		info, ok := ep.Get(key)
		require.True(t, ok)
		matched = append(matched, info.(*attrprefix.PrefixCacheMatchInfo).MatchBlocks())
	}
	return matched
}

// servedAt returns response metadata in which the proxy reports it served the
// request from hostPort.
func servedAt(hostPort string) map[string]any {
	return map[string]any{metadata.DestinationEndpointNamespace: map[string]any{metadata.DestinationEndpointServedKey: hostPort}}
}

// nextTurnBlocks returns the number of blocks of contPrompt followed by contCompletion.
func nextTurnBlocks() int {
	req := completionsRequest(contPrompt + contCompletion)
	return len(prefixhash.GetBlockHashes(context.Background(), req, contBlockSize, defaultMaxPrefixBlocks)[0])
}

// fullPromptBlocks is the number of contPrompt blocks a request starting with
// contPrompt followed by more text shares with contPrompt itself.
var fullPromptBlocks = len(contPrompt) / (fwkrequest.BytesPerToken * contBlockSize)

// estimateTokenProducer selects the zero-config estimate backend.
const estimateTokenProducer = `{}`

func TestContinuationIndexedForServingEndpoint(t *testing.T) {
	f := newContinuationFixture(t, estimateTokenProducer)
	f.serve(t, completionsRequest(contPrompt), &fwkrh.Completion{Text: contCompletion, FinishReason: "stop"}, fwkrh.TerminationCauseNatural)

	decode, prefill := f.nextTurn(t)
	assert.Equal(t, nextTurnBlocks(), decode, "decode endpoint credited for prompt and completion")
	assert.Equal(t, fullPromptBlocks, prefill, "prefill endpoint credited for the prompt only")
}

// TestContinuationIndexedForServedEndpoint ends a request the decode profile
// picked decode and then other for, with the response metadata naming the
// endpoint the proxy served it from.
func TestContinuationIndexedForServedEndpoint(t *testing.T) {
	tests := []struct {
		name        string
		reqMetadata map[string]any
		wantDecode  int
		wantOther   int
	}{
		{name: "served_not_reported", wantDecode: nextTurnBlocks()},
		{name: "served_by_first_pick", reqMetadata: servedAt("10.0.0.1:8000"), wantDecode: nextTurnBlocks()},
		{name: "served_by_later_pick", reqMetadata: servedAt("10.0.0.9:8000"), wantDecode: fullPromptBlocks, wantOther: nextTurnBlocks()},
		{name: "served_by_unpicked_endpoint", reqMetadata: servedAt("10.0.0.7:8000"), wantDecode: fullPromptBlocks},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			f := newContinuationFixture(t, estimateTokenProducer)
			req := completionsRequest(contPrompt)
			f.scheduleOn(t, req, f.decode, f.other)
			f.endStreamWithMetadata(t, req, tt.reqMetadata, &fwkrh.Completion{Text: contCompletion, FinishReason: "stop"}, fwkrh.TerminationCauseNatural)

			matched := f.nextTurnOn(t, f.decode, f.other)
			assert.Equal(t, tt.wantDecode, matched[0], "decode endpoint")
			assert.Equal(t, tt.wantOther, matched[1], "other endpoint")
		})
	}
}

// TestContinuationNotIndexedAfterRequestAbandoned covers a request the director
// abandons after this plugin's PreRequest, as when a later PreRequest plugin fails.
func TestContinuationNotIndexedAfterRequestAbandoned(t *testing.T) {
	f := newContinuationFixture(t, estimateTokenProducer)
	req := completionsRequest(contPrompt)
	f.schedule(t, req)
	_, tracked := f.p.pluginState.LastAccessTime(req.RequestID)
	require.True(t, tracked, "continuation state held after PreRequest")

	f.p.RequestAbandoned(context.Background(), req)
	_, tracked = f.p.pluginState.LastAccessTime(req.RequestID)
	require.False(t, tracked, "continuation state released by RequestAbandoned")

	f.endStream(t, req, &fwkrh.Completion{Text: contCompletion, FinishReason: "stop"}, fwkrh.TerminationCauseNatural)
	decode, prefill := f.nextTurn(t)
	assert.Equal(t, prefill, decode, "decode endpoint gets no continuation credit")
}

// TestContinuationTrackingKeepsFailedResponseRollback checks that a stream torn
// down before its first chunk removes the prompt entries whether or not the
// request is tracked for continuation.
func TestContinuationTrackingKeepsFailedResponseRollback(t *testing.T) {
	tests := []struct {
		name    string
		mutate  func(*fwksched.InferenceRequest)
		tracked bool
	}{
		{name: "tracked", tracked: true},
		{name: "not tracked", mutate: func(r *fwksched.InferenceRequest) { r.Body.Stream = true }},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			f := newContinuationFixture(t, estimateTokenProducer)
			req := completionsRequest(contPrompt)
			if tt.mutate != nil {
				tt.mutate(req)
			}
			f.schedule(t, req)
			_, err := plugin.ReadPluginStateKey[*continuationState](f.p.pluginState, req.RequestID, continuationStateKey)
			require.Equal(t, tt.tracked, err == nil)

			f.p.ResponseBody(context.Background(), req, &fwkrh.Response{
				RequestID:        req.RequestID,
				StartOfStream:    true,
				EndOfStream:      true,
				TerminationCause: fwkrh.TerminationCauseClientDisconnect,
				Completion:       &fwkrh.Completion{Text: contCompletion, FinishReason: "stop"},
			}, f.decode.GetMetadata())
			f.p.wg.Wait()

			decode, prefill := f.nextTurn(t)
			assert.Zero(t, decode, "decode endpoint entries removed")
			assert.Zero(t, prefill, "prefill endpoint entries removed")
		})
	}
}

// TestContinuationKeepsLeadingBlocksWithinCapacity checks that a continuation
// longer than the endpoint's LRU leaves a run from block 0, which the indexer's
// prefix match requires.
func TestContinuationKeepsLeadingBlocksWithinCapacity(t *testing.T) {
	const capacity = 3
	require.Greater(t, nextTurnBlocks(), capacity)
	f := newContinuationFixtureWithCapacity(t, estimateTokenProducer, capacity)
	f.serve(t, completionsRequest(contPrompt), &fwkrh.Completion{Text: contCompletion, FinishReason: "stop"}, fwkrh.TerminationCauseNatural)

	decode, prefill := f.nextTurn(t)
	assert.Equal(t, capacity, decode, "decode endpoint keeps the leading blocks")
	assert.Equal(t, fullPromptBlocks, prefill, "prefill endpoint is not evicted by the continuation")
}

// gatedIndexer holds the first Add until release is closed and records the
// length of each Add in the order the inserts are applied.
type gatedIndexer struct {
	indexerInterface
	waiting, release chan struct{}
	passed           atomic.Bool
	mu               sync.Mutex
	applied          []int
}

func (g *gatedIndexer) Add(hashes []blockHash, s server) []blockHash {
	if g.passed.CompareAndSwap(false, true) {
		close(g.waiting)
		<-g.release
	}
	inserted := g.indexerInterface.Add(hashes, s)
	g.mu.Lock()
	g.applied = append(g.applied, len(hashes))
	g.mu.Unlock()
	return inserted
}

func (g *gatedIndexer) appliedLens() []int {
	g.mu.Lock()
	defer g.mu.Unlock()
	return append([]int(nil), g.applied...)
}

// TestContinuationIndexedAfterLatePromptInsert holds PreRequest's prompt
// insert until the response has ended. At capacity, a prompt insert applied
// after the continuation would evict the continuation's first completion block
// with the prompt's zero-padded last block.
func TestContinuationIndexedAfterLatePromptInsert(t *testing.T) {
	const capacity = 3
	f := newContinuationFixtureWithCapacity(t, estimateTokenProducer, capacity)
	synctest.Test(t, func(t *testing.T) {
		gate := &gatedIndexer{indexerInterface: f.p.indexerInst, waiting: make(chan struct{}), release: make(chan struct{})}
		f.p.indexerInst = gate
		req := completionsRequest(contPrompt)

		ctx := context.Background()
		require.NoError(t, f.p.Produce(ctx, req, []fwksched.Endpoint{f.decode, f.prefill}))
		require.NoError(t, f.p.PreRequest(ctx, req, &fwksched.SchedulingResult{
			PrimaryProfileName: "decode",
			PrefillProfileName: "prefill",
			ProfileResults: map[string]*fwksched.ProfileRunResult{
				"decode":  {TargetEndpoints: []fwksched.Endpoint{f.decode}},
				"prefill": {TargetEndpoints: []fwksched.Endpoint{f.prefill}},
			},
		}))
		<-gate.waiting
		f.p.ResponseBody(ctx, req, &fwkrh.Response{
			RequestID:        req.RequestID,
			StartOfStream:    true,
			EndOfStream:      true,
			TerminationCause: fwkrh.TerminationCauseNatural,
			Completion:       &fwkrh.Completion{Text: contCompletion, FinishReason: "stop"},
		}, f.decode.GetMetadata())
		// Let a continuation insert that does not wait for the prompt land first.
		synctest.Wait()
		close(gate.release)
		f.p.wg.Wait()

		full := nextTurnBlocks()
		applied := gate.appliedLens()
		require.NotEmpty(t, applied)
		assert.Equal(t, full, applied[len(applied)-1], "continuation inserted after the prompt, applied %v", applied)
		decode, _ := f.nextTurn(t)
		assert.Equal(t, capacity, decode, "decode endpoint keeps the leading continuation blocks")
	})
}

// TestContinuationBackendRecordedAtStartup runs the startup sequence: missing
// producers are created, then dependencies are validated.
func TestContinuationBackendRecordedAtStartup(t *testing.T) {
	tests := []struct {
		name          string
		tokenProducer string
		want          bool
	}{
		{name: "auto-created token-producer", want: true},
		{name: "configured estimate token-producer", tokenProducer: estimateTokenProducer, want: true},
		{name: "configured vllm token-producer", tokenProducer: `{"modelName":"test-model"}`},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			handle := testHandle()
			p, err := ApproxPrefixCacheFactory(ApproxPrefixCachePluginType, nil, handle)
			require.NoError(t, err)
			handle.AddPlugin(p.TypedName().Name, p)
			if tt.tokenProducer != "" {
				tp, err := tokenproducer.PluginFactory(tokenproducer.PluginType, plugin.StrictDecoder(json.RawMessage(tt.tokenProducer)), handle)
				require.NoError(t, err)
				handle.AddPlugin(tokenproducer.PluginType, tp)
			}
			require.NoError(t, eppdatalayer.CreateMissingDataProducers(handle.Context(),
				map[string]string{tokenproducer.TokenizedPromptDataKey.String(): tokenproducer.PluginType},
				map[string]plugin.FactoryFunc{tokenproducer.PluginType: tokenproducer.PluginFactory}, handle))
			producer := p.(*dataProducer)
			assert.False(t, producer.estimateTokens.Load(), "not recorded before dependency validation")

			_, err = eppdatalayer.ValidateAndOrderDataDependencies(handle.GetAllPlugins())
			require.NoError(t, err)
			assert.Equal(t, tt.want, producer.estimateTokens.Load())
		})
	}
}

func TestContinuationNotIndexed(t *testing.T) {
	completion := &fwkrh.Completion{Text: contCompletion, FinishReason: "stop"}
	tests := []struct {
		name          string
		tokenProducer string
		unvalidated   bool
		mutate        func(*fwksched.InferenceRequest)
		completion    *fwkrh.Completion
		cause         fwkrh.TerminationCause
	}{
		{name: "no completion text (error status, oversized body, several choices)", cause: fwkrh.TerminationCauseNatural},
		{name: "client disconnect", completion: completion, cause: fwkrh.TerminationCauseClientDisconnect},
		{name: "error termination", completion: completion, cause: fwkrh.TerminationCauseError},
		{
			name:       "echo enabled",
			mutate:     func(r *fwksched.InferenceRequest) { r.Body.Completions.Echo = json.RawMessage("true") },
			completion: completion, cause: fwkrh.TerminationCauseNatural,
		},
		{
			name:       "streaming request",
			mutate:     func(r *fwksched.InferenceRequest) { r.Body.Stream = true },
			completion: completion, cause: fwkrh.TerminationCauseNatural,
		},
		{
			name:          "vllm token-producer backend",
			tokenProducer: `{"modelName":"test-model"}`,
			completion:    completion, cause: fwkrh.TerminationCauseNatural,
		},
		{
			name:        "token-producer backend not validated",
			unvalidated: true,
			completion:  completion, cause: fwkrh.TerminationCauseNatural,
		},
		{
			name: "token IDs not the estimate encoding of the prompt",
			mutate: func(r *fwksched.InferenceRequest) {
				r.Body.TokenizedRequest.Prompts[0].TokenIDs = []uint32{1, 2, 3, 4, 5, 6, 7, 8}
			},
			completion: completion, cause: fwkrh.TerminationCauseNatural,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			tokenProducer := cmp.Or(tt.tokenProducer, estimateTokenProducer)
			if tt.unvalidated {
				tokenProducer = ""
			}
			f := newContinuationFixture(t, tokenProducer)
			req := completionsRequest(contPrompt)
			if tt.mutate != nil {
				tt.mutate(req)
			}
			f.serve(t, req, tt.completion, tt.cause)

			decode, prefill := f.nextTurn(t)
			assert.Equal(t, prefill, decode, "decode endpoint gets no continuation credit")
		})
	}
}

// TestEstimateContinuationKeys shows why continuation keys are computed from
// the concatenated bytes: the prompt's own keys end in a zero-padded
// pseudo-token and a partial block that the next turn does not produce.
func TestEstimateContinuationKeys(t *testing.T) {
	keys := func(text string) []prefixhash.BlockHash {
		return prefixhash.GetBlockHashes(context.Background(), completionsRequest(text), contBlockSize, defaultMaxPrefixBlocks)[0]
	}
	promptKeys, nextTurn := keys(contPrompt), keys(contPrompt+contCompletion)
	shared := 0
	for shared < min(len(promptKeys), len(nextTurn)) && promptKeys[shared] == nextTurn[shared] {
		shared++
	}
	assert.Equal(t, fullPromptBlocks, shared)
}

func TestContinuationOffByDefault(t *testing.T) {
	f := newContinuationFixtureWithParams(t, estimateTokenProducer, defaultLRUCapacityPerServer, `{}`, testHandle())
	f.serve(t, completionsRequest(contPrompt), &fwkrh.Completion{Text: contCompletion, FinishReason: "stop"}, fwkrh.TerminationCauseNatural)

	decode, prefill := f.nextTurn(t)
	assert.Equal(t, fullPromptBlocks, decode, "decode endpoint credited for the prompt only")
	assert.Equal(t, fullPromptBlocks, prefill)
}

// TestContinuationOffSkipsPromptExtraction checks that with completion
// indexing off, the request path does not pack the prompt.
func TestContinuationOffSkipsPromptExtraction(t *testing.T) {
	f := newContinuationFixtureWithParams(t, estimateTokenProducer, defaultLRUCapacityPerServer, `{}`, testHandle())
	req := completionsRequest(contPrompt)
	picked := []fwksched.Endpoint{f.decode}
	target := f.p.makeserver(f.decode)
	allocs := testing.AllocsPerRun(10, func() {
		f.p.trackContinuation(context.Background(), req, picked, &target, contBlockSize, 0)
	})
	assert.Zero(t, allocs)
}

// TestContinuationNotCreditedToPrefillWhenDecodeExcluded covers a disaggregated
// request recorded on the prefill endpoint only. The prefill endpoint does not
// hold the generated text's KV.
func TestContinuationNotCreditedToPrefillWhenDecodeExcluded(t *testing.T) {
	f := newContinuationFixtureWithParams(t, estimateTokenProducer, defaultLRUCapacityPerServer,
		`{"indexCompletions":true,"excludeDecodeWhenDisaggregated":true}`, testHandle())
	f.serve(t, completionsRequest(contPrompt), &fwkrh.Completion{Text: contCompletion, FinishReason: "stop"}, fwkrh.TerminationCauseNatural)

	decode, prefill := f.nextTurn(t)
	assert.Equal(t, 0, decode)
	assert.Equal(t, fullPromptBlocks, prefill, "prefill endpoint credited for the prompt only")
}

// contKeys returns the block hashes of a single-prompt request carrying text.
func contKeys(text string) []blockHash {
	return prefixhash.GetBlockHashes(context.Background(), completionsRequest(text), contBlockSize, defaultMaxPrefixBlocks)[0]
}

// newSyncedContinuationFixture opts into continuation indexing with a
// CrossReplicaSyncer configured and a recent window of windowHashes hashes.
func newSyncedContinuationFixture(t *testing.T, windowHashes int) *continuationFixture {
	t.Helper()
	params, err := json.Marshal(map[string]any{"indexCompletions": true, "maxSyncedTokens": windowHashes * contBlockSize})
	require.NoError(t, err)
	return newContinuationFixtureWithParams(t, estimateTokenProducer, defaultLRUCapacityPerServer, string(params), testHandleWithSyncer())
}

func (f *continuationFixture) window(endpoint fwksched.Endpoint) [][]blockHash {
	return f.p.recent.snapshot(f.p.makeserver(endpoint).String())
}

func TestContinuationReplacesPromptInRecentWindow(t *testing.T) {
	f := newSyncedContinuationFixture(t, 100)
	f.serve(t, completionsRequest(contPrompt), &fwkrh.Completion{Text: contCompletion, FinishReason: "stop"}, fwkrh.TerminationCauseNatural)

	assert.Equal(t, [][]blockHash{contKeys(contPrompt + contCompletion)}, f.window(f.decode),
		"decode window holds the continuation in place of the prompt")
	assert.Equal(t, [][]blockHash{contKeys(contPrompt)}, f.window(f.prefill))
}

// TestContinuationRecordedInServedEndpointWindow ends a request the proxy
// served from the decode profile's second pick, with a CrossReplicaSyncer
// configured. Only the first pick's window holds the request's prompt entry.
func TestContinuationRecordedInServedEndpointWindow(t *testing.T) {
	f := newSyncedContinuationFixture(t, 100)
	req := completionsRequest(contPrompt)
	f.scheduleOn(t, req, f.decode, f.other)
	f.endStreamWithMetadata(t, req, servedAt("10.0.0.9:8000"), &fwkrh.Completion{Text: contCompletion, FinishReason: "stop"}, fwkrh.TerminationCauseNatural)

	assert.Equal(t, [][]blockHash{contKeys(contPrompt + contCompletion)}, f.window(f.other), "served endpoint's window holds the continuation")
	assert.Equal(t, [][]blockHash{contKeys(contPrompt)}, f.window(f.decode), "first pick's window keeps the prompt")
}

// TestContinuationReplacesOnlyItsOwnPromptInRecentWindow serves two requests
// with the same prompt on the same endpoint and ends them out of order.
func TestContinuationReplacesOnlyItsOwnPromptInRecentWindow(t *testing.T) {
	f := newSyncedContinuationFixture(t, 100)
	first, second := completionsRequest(contPrompt), completionsRequest(contPrompt)
	f.schedule(t, first)
	f.p.wg.Wait()
	f.schedule(t, second)
	f.p.wg.Wait()
	prompt, continuation := contKeys(contPrompt), contKeys(contPrompt+contCompletion)

	f.endStream(t, second, &fwkrh.Completion{Text: contCompletion, FinishReason: "stop"}, fwkrh.TerminationCauseNatural)
	assert.Equal(t, [][]blockHash{prompt, continuation}, f.window(f.decode))
	f.endStream(t, first, &fwkrh.Completion{Text: contCompletion, FinishReason: "stop"}, fwkrh.TerminationCauseNatural)
	assert.Equal(t, [][]blockHash{continuation, continuation}, f.window(f.decode))
}

// TestContinuationSkipsRecentWindowAfterPromptTrimmed ends a request whose
// prompt entry has left the window. An identical prompt entry of another
// request and newer entries stay as they are.
func TestContinuationSkipsRecentWindowAfterPromptTrimmed(t *testing.T) {
	prompt, other := contKeys(contPrompt), contKeys("Pack my box with five dozen liquor jugs. ")
	f := newSyncedContinuationFixture(t, len(prompt)+len(other))
	first, second := completionsRequest(contPrompt), completionsRequest(contPrompt)
	f.schedule(t, first)
	f.p.wg.Wait()
	f.schedule(t, second)
	f.p.wg.Wait()
	f.p.recent.record(f.p.makeserver(f.decode).String(), other)
	require.Equal(t, [][]blockHash{prompt, other}, f.window(f.decode))

	f.endStream(t, first, &fwkrh.Completion{Text: contCompletion, FinishReason: "stop"}, fwkrh.TerminationCauseNatural)
	assert.Equal(t, [][]blockHash{prompt, other}, f.window(f.decode))
	decode, _ := f.nextTurn(t)
	assert.Equal(t, nextTurnBlocks(), decode, "local indexer still credits the continuation")
}

func TestAbandonedPromptStaysOutOfRecentWindowAfterLateCompletion(t *testing.T) {
	f := newSyncedContinuationFixture(t, 100)
	req := completionsRequest(contPrompt)
	f.schedule(t, req)
	f.p.RequestAbandoned(t.Context(), req)
	f.endStream(t, req, &fwkrh.Completion{Text: contCompletion, FinishReason: "stop"}, fwkrh.TerminationCauseNatural)
	assert.Nil(t, f.window(f.decode))
}

func TestContinuationLeavesRecentWindowWhenNotIndexed(t *testing.T) {
	tests := []struct {
		name string
		end  func(*continuationFixture, *fwksched.InferenceRequest)
	}{
		{name: "client_disconnect", end: func(f *continuationFixture, req *fwksched.InferenceRequest) {
			f.endStream(t, req, &fwkrh.Completion{Text: contCompletion, FinishReason: "stop"}, fwkrh.TerminationCauseClientDisconnect)
		}},
		{name: "late_response_after_release", end: func(f *continuationFixture, req *fwksched.InferenceRequest) {
			f.endStream(t, req, nil, fwkrh.TerminationCauseNatural)
			f.endStream(t, req, &fwkrh.Completion{Text: contCompletion, FinishReason: "stop"}, fwkrh.TerminationCauseNatural)
		}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			f := newSyncedContinuationFixture(t, 100)
			req := completionsRequest(contPrompt)
			f.schedule(t, req)
			tt.end(f, req)
			assert.Equal(t, [][]blockHash{contKeys(contPrompt)}, f.window(f.decode))
		})
	}
}

// TestContinuationReplacesLatePromptEntry holds PreRequest's prompt insert
// until the response has ended, with a CrossReplicaSyncer configured.
func TestContinuationReplacesLatePromptEntry(t *testing.T) {
	f := newSyncedContinuationFixture(t, 100)
	synctest.Test(t, func(t *testing.T) {
		gate := &gatedIndexer{indexerInterface: f.p.indexerInst, waiting: make(chan struct{}), release: make(chan struct{})}
		f.p.indexerInst = gate
		req := completionsRequest(contPrompt)

		f.schedule(t, req)
		<-gate.waiting
		f.p.ResponseBody(context.Background(), req, &fwkrh.Response{
			RequestID:        req.RequestID,
			StartOfStream:    true,
			EndOfStream:      true,
			TerminationCause: fwkrh.TerminationCauseNatural,
			Completion:       &fwkrh.Completion{Text: contCompletion, FinishReason: "stop"},
		}, f.decode.GetMetadata())
		synctest.Wait()
		close(gate.release)
		f.p.wg.Wait()

		assert.Equal(t, [][]blockHash{contKeys(contPrompt + contCompletion)}, f.window(f.decode))
		assert.Equal(t, [][]blockHash{contKeys(contPrompt)}, f.window(f.prefill))
	})
}
