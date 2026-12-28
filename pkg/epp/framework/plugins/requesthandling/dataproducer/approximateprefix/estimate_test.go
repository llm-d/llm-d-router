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
	"fmt"
	"testing"

	"github.com/google/uuid"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	k8stypes "k8s.io/apimachinery/pkg/types"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
)

func TestEstimateCachedTokens(t *testing.T) {
	disableMinBlockSizeClamp(t)
	cfg := config{BlockSizeTokens: 2, MaxPrefixBlocksToMatch: defaultMaxPrefixBlocks, LRUCapacityPerServer: defaultLRUCapacityPerServer}
	p, err := newDataProducer(context.Background(), ApproxPrefixCachePluginType, cfg, testHandle())
	require.NoError(t, err)
	endpoint := func(name string) fwksched.Endpoint {
		return fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: name, Namespace: "default"}},
			fwkdl.NewMetrics(), fwkdl.NewAttributes())
	}
	decode0, decode1, prefill := endpoint("decode-0"), endpoint("decode-1"), endpoint("prefill-0")

	// Dispatch an 8-token prompt to decode-0 (with prefill-0 as its prefill endpoint) so the index holds it there.
	cached := []uint32{1, 2, 3, 4, 5, 6, 7, 8}
	dispatchPrompt(p, cfg, decode0, prefill, cached)
	p.wg.Wait()

	request := func(body *fwkrequest.InferenceRequestBody) *fwksched.InferenceRequest {
		return &fwksched.InferenceRequest{RequestID: uuid.NewString(), TargetModel: "test-model1", Body: body}
	}
	extended := &reqcommon.PromptTokens{TokenIDs: append(append([]uint32{}, cached...), 9, 10, 11)}
	plain := &fwkrequest.InferenceRequestBody{}

	assert.Equal(t, 8, p.EstimateCachedTokens(context.Background(), request(plain), extended, []fwksched.Endpoint{decode0, decode1}),
		"the best endpoint holds the 8 dispatched tokens")
	assert.Zero(t, p.EstimateCachedTokens(context.Background(), request(plain), extended, []fwksched.Endpoint{decode1}),
		"an endpoint the prompt was not sent to holds nothing")
	assert.Equal(t, 4, p.EstimateCachedTokens(context.Background(), request(plain),
		&reqcommon.PromptTokens{TokenIDs: []uint32{1, 2, 3, 4, 99, 100}}, []fwksched.Endpoint{decode0}),
		"a prompt sharing two blocks matches two blocks")

	salted := &fwkrequest.InferenceRequestBody{Completions: &fwkrequest.CompletionsRequest{CacheSalt: "tenant-b"}}
	assert.Zero(t, p.EstimateCachedTokens(context.Background(), request(salted), extended, []fwksched.Endpoint{decode0}),
		"a different cache salt hashes to different blocks")

	t.Run("records nothing", func(t *testing.T) {
		req := request(plain)
		novel := &reqcommon.PromptTokens{TokenIDs: []uint32{50, 51, 52, 53}}
		assert.Zero(t, p.EstimateCachedTokens(context.Background(), req, novel, []fwksched.Endpoint{decode0}))
		p.wg.Wait()
		assert.Zero(t, p.EstimateCachedTokens(context.Background(), request(plain), novel, []fwksched.Endpoint{decode0}),
			"an estimate must not add the prompt to the index")
		_, err := plugin.ReadPluginStateKey[*SchedulingContextState](p.PluginState(), req.RequestID, plugin.StateKey(ApproxPrefixCachePluginType))
		assert.Error(t, err, "an estimate must not leave scheduling state for the request")
	})

	t.Run("degenerate inputs", func(t *testing.T) {
		ctx := context.Background()
		assert.Zero(t, p.EstimateCachedTokens(ctx, nil, extended, []fwksched.Endpoint{decode0}))
		assert.Zero(t, p.EstimateCachedTokens(ctx, request(nil), extended, []fwksched.Endpoint{decode0}))
		assert.Zero(t, p.EstimateCachedTokens(ctx, request(plain), nil, []fwksched.Endpoint{decode0}))
		assert.Zero(t, p.EstimateCachedTokens(ctx, request(plain), &reqcommon.PromptTokens{}, []fwksched.Endpoint{decode0}))
		assert.Zero(t, p.EstimateCachedTokens(ctx, request(plain), extended, nil))
	})
}

// BenchmarkEstimateCachedTokens measures one estimate over 16 endpoints for a 2048-token prompt whose first half one
// endpoint holds.
func BenchmarkEstimateCachedTokens(b *testing.B) {
	cfg := config{BlockSizeTokens: 16, MaxPrefixBlocksToMatch: defaultMaxPrefixBlocks, LRUCapacityPerServer: defaultLRUCapacityPerServer}
	p, err := newDataProducer(context.Background(), ApproxPrefixCachePluginType, cfg, testHandle())
	require.NoError(b, err)
	endpoints := make([]fwksched.Endpoint, 16)
	for i := range endpoints {
		endpoints[i] = fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: fmt.Sprintf("decode-%d", i), Namespace: "default"}},
			fwkdl.NewMetrics(), fwkdl.NewAttributes())
	}
	prompt := make([]uint32, 2048)
	for i := range prompt {
		prompt[i] = uint32(i)
	}
	dispatchPrompt(p, cfg, endpoints[3], endpoints[0], prompt[:1024])
	p.wg.Wait()
	request := &fwksched.InferenceRequest{RequestID: "bench", TargetModel: "test-model1", Body: &fwkrequest.InferenceRequestBody{}}
	tokens := &reqcommon.PromptTokens{TokenIDs: prompt}
	if got := p.EstimateCachedTokens(context.Background(), request, tokens, endpoints); got != 1024 {
		b.Fatalf("estimate = %d, want 1024", got)
	}
	b.ReportAllocs()
	for b.Loop() {
		p.EstimateCachedTokens(context.Background(), request, tokens, endpoints)
	}
}
