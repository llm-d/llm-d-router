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

package burstprefix

import (
	"context"
	"sync"
	"testing"
	"testing/synctest"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
)

func tokenizedRequest(tokens []uint32) *fwksched.InferenceRequest {
	return &fwksched.InferenceRequest{
		Body: &fwkrequest.InferenceRequestBody{
			TokenizedRequest: &fwkrequest.TokenizedRequest{Prompts: []fwkrequest.PromptTokens{{TokenIDs: tokens}}},
		},
	}
}

// assignedReplica returns the name of the endpoint this producer steered the
// request to (the one scored with a non-zero match), or "" if none.
func (p *dataProducer) assignedReplica(t *testing.T, endpoints []fwksched.Endpoint) string {
	t.Helper()
	for _, ep := range endpoints {
		v, ok := ep.Get(p.dk)
		require.True(t, ok, "PrefixCacheMatchInfo must be attached to every endpoint")
		info, ok := v.(*attrprefix.PrefixCacheMatchInfo)
		require.True(t, ok)
		if info.MatchBlocks() > 0 {
			return ep.GetMetadata().ID.Name
		}
	}
	return ""
}

func TestNew_RejectsInvalidConfig(t *testing.T) {
	_, err := newDataProducer(context.Background(), "burst", config{WindowDurationMs: 0, MaxPerReplica: -1, BlockSizeTokens: 64})
	assert.Error(t, err, "windowDurationMs must be > 0")

	_, err = newDataProducer(context.Background(), "burst", config{WindowDurationMs: 100, MaxPerReplica: 0, BlockSizeTokens: 64})
	assert.Error(t, err, "maxPerReplica 0 is invalid")

	_, err = newDataProducer(context.Background(), "burst", config{WindowDurationMs: 100, MaxPerReplica: -1, BlockSizeTokens: 0})
	assert.Error(t, err, "blockSizeTokens must be > 0")

	_, err = newDataProducer(context.Background(), "burst", config{WindowDurationMs: 100, MaxPerReplica: -1, BlockSizeTokens: 64, BalanceBy: "bogus"})
	assert.Error(t, err, "balanceBy must be requests or tokens")
}

func TestProduce_ColocatesIdenticalPromptBurst(t *testing.T) {
	p, err := newDataProducer(context.Background(), "burst", config{WindowDurationMs: 100, MaxPerReplica: unlimitedPerReplica, BlockSizeTokens: 4, MaxBatchSize: unlimitedBatchSize})
	require.NoError(t, err)

	const samples = 8
	names := make([]string, samples)
	var wg sync.WaitGroup
	for i := 0; i < samples; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			// Each request sees its own snapshot of the same four replicas.
			endpoints := []fwksched.Endpoint{
				testEndpoint("pod1"), testEndpoint("pod2"), testEndpoint("pod3"), testEndpoint("pod4"),
			}
			err := p.Produce(context.Background(), tokenizedRequest([]uint32{1, 2, 3, 4, 5, 6, 7, 8}), endpoints)
			assert.NoError(t, err)
			names[i] = p.assignedReplica(t, endpoints)
		}(i)
	}
	wg.Wait()

	for i := 0; i < samples; i++ {
		assert.NotEmpty(t, names[i], "every sample of a duplicated prompt must be assigned a replica")
		assert.Equal(t, names[0], names[i], "all samples of one prompt must co-locate on the same replica")
	}
}

func TestProduce_SingletonHasNoAffinity(t *testing.T) {
	p, err := newDataProducer(context.Background(), "burst", config{WindowDurationMs: 50, MaxPerReplica: unlimitedPerReplica, BlockSizeTokens: 4, MaxBatchSize: unlimitedBatchSize})
	require.NoError(t, err)

	endpoints := []fwksched.Endpoint{testEndpoint("pod1"), testEndpoint("pod2")}
	err = p.Produce(context.Background(), tokenizedRequest([]uint32{1, 2, 3, 4}), endpoints)
	require.NoError(t, err)

	assert.Empty(t, p.assignedReplica(t, endpoints),
		"a lone request in a window shares no prompt and must not be steered")
}

func TestProduce_CancelledContextBeforeSeal(t *testing.T) {
	// A long window guarantees the batch cannot seal on its own before the
	// already-cancelled context is observed.
	p, err := newDataProducer(context.Background(), "burst", config{WindowDurationMs: maxWindowDurationMs, MaxPerReplica: unlimitedPerReplica, BlockSizeTokens: 4, MaxBatchSize: unlimitedBatchSize})
	require.NoError(t, err)

	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	endpoints := []fwksched.Endpoint{testEndpoint("pod1"), testEndpoint("pod2")}
	err = p.Produce(ctx, tokenizedRequest([]uint32{1, 2, 3, 4}), endpoints)
	require.ErrorIs(t, err, context.Canceled)
	p.mu.Lock()
	opened := p.batch != nil
	p.mu.Unlock()
	assert.False(t, opened, "a pre-cancelled request must not start a window")

	for _, ep := range endpoints {
		v, ok := ep.Get(p.dk)
		if !ok {
			continue // no affinity attached is expected when Produce returns early
		}
		info, ok := v.(*attrprefix.PrefixCacheMatchInfo)
		require.True(t, ok)
		assert.Zero(t, info.MatchBlocks(), "a cancelled request must not produce a non-zero match")
	}
}

func TestProduce_CancelledRequestLeavesOpenBatch(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		cfg := defaultConfig
		cfg.MaxBatchSize = 3
		cfg.BlockSizeTokens = 4
		cfg.MaxPerReplica = unlimitedPerReplica
		p, err := newDataProducer(t.Context(), "burst", cfg)
		require.NoError(t, err)

		enqueue := func(ctx context.Context, tokens []uint32) ([]fwksched.Endpoint, <-chan error) {
			pods := []fwksched.Endpoint{testEndpoint("pod1")}
			done := make(chan error, 1)
			go func() { done <- p.Produce(ctx, tokenizedRequest(tokens), pods) }()
			synctest.Wait()
			return pods, done
		}

		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		shared := []uint32{1, 2, 3, 4}
		other := []uint32{5, 6, 7, 8}
		first, firstDone := enqueue(t.Context(), shared)
		cancelled, cancelledDone := enqueue(ctx, other)
		last, lastDone := enqueue(t.Context(), shared)
		cancel()
		require.ErrorIs(t, <-cancelledDone, context.Canceled)
		_, ok := cancelled[0].Get(p.dk)
		assert.False(t, ok)

		// The replacement fits, but its only matching peer has left the window.
		replacement := []fwksched.Endpoint{testEndpoint("pod1")}
		require.NoError(t, p.Produce(t.Context(), tokenizedRequest(other), replacement))
		require.NoError(t, <-firstDone)
		require.NoError(t, <-lastDone)
		assert.Empty(t, p.assignedReplica(t, replacement))
		assert.Equal(t, "pod1", p.assignedReplica(t, first))
		assert.Equal(t, "pod1", p.assignedReplica(t, last))
	})
}

type cancelOnPutEndpoint struct {
	fwksched.Endpoint
	cancel context.CancelFunc
}

func (e cancelOnPutEndpoint) Put(key plugin.DataKey, value fwkdl.Cloneable) {
	e.Endpoint.Put(key, value)
	e.cancel()
}

func TestProduce_CancelledDuringPublication(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		cfg := defaultConfig
		cfg.BlockSizeTokens = 4
		p, err := newDataProducer(t.Context(), "burst", cfg)
		require.NoError(t, err)
		prompt := []uint32{1, 2, 3, 4}
		peer := []fwksched.Endpoint{testEndpoint("pod1"), testEndpoint("pod2")}
		done := make(chan error, 1)
		go func() { done <- p.Produce(t.Context(), tokenizedRequest(prompt), peer) }()
		synctest.Wait()

		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		pods := []fwksched.Endpoint{cancelOnPutEndpoint{testEndpoint("pod1"), cancel}, testEndpoint("pod2")}
		err = p.Produce(ctx, tokenizedRequest(prompt), pods)
		require.ErrorIs(t, err, context.Canceled)
		require.NoError(t, <-done)
		assert.Equal(t, "pod1", p.assignedReplica(t, peer))
		assert.Equal(t, "pod1", p.assignedReplica(t, pods[:1]))
		_, ok := pods[1].Get(p.dk)
		require.False(t, ok)
	})
}

func TestProduce_SecondWindowAfterSeal(t *testing.T) {
	p, err := newDataProducer(context.Background(), "burst", config{WindowDurationMs: 30, MaxPerReplica: unlimitedPerReplica, BlockSizeTokens: 4, MaxBatchSize: unlimitedBatchSize})
	require.NoError(t, err)

	runWindow := func(prompt []uint32) []string {
		const samples = 4
		names := make([]string, samples)
		var wg sync.WaitGroup
		for i := 0; i < samples; i++ {
			wg.Add(1)
			go func(i int) {
				defer wg.Done()
				endpoints := []fwksched.Endpoint{testEndpoint("pod1"), testEndpoint("pod2"), testEndpoint("pod3")}
				assert.NoError(t, p.Produce(context.Background(), tokenizedRequest(prompt), endpoints))
				names[i] = p.assignedReplica(t, endpoints)
			}(i)
		}
		wg.Wait()
		return names
	}

	first := runWindow([]uint32{1, 2, 3, 4, 5, 6, 7, 8})

	// seal must detach the batch so the next request opens a fresh window.
	p.mu.Lock()
	reset := p.batch == nil
	p.mu.Unlock()
	assert.True(t, reset, "seal must reset p.batch to nil after the first window")

	second := runWindow([]uint32{9, 10, 11, 12, 13, 14, 15, 16})

	for i := range first {
		assert.NotEmpty(t, first[i], "every first-window sample must be assigned")
		assert.Equal(t, first[0], first[i], "first-window samples must co-locate")
	}
	for i := range second {
		assert.NotEmpty(t, second[i], "every second-window sample must be assigned")
		assert.Equal(t, second[0], second[i], "second-window samples must co-locate")
	}
}

// mmTokenizedRequest builds a request whose prompt is text, a media placeholder
// run, and text, carrying the media's feature: the shape vLLM renders for a
// multimodal prompt, where the placeholder tokens are the same for every media
// of a size and only the feature hash tells two apart.
func mmTokenizedRequest(imageHash string) *fwksched.InferenceRequest {
	const placeholder = 9
	return &fwksched.InferenceRequest{
		Body: &fwkrequest.InferenceRequestBody{
			TokenizedRequest: &fwkrequest.TokenizedRequest{Prompts: []fwkrequest.PromptTokens{{
				TokenIDs: []uint32{1, 2, 3, 4, placeholder, placeholder, placeholder, placeholder, placeholder, placeholder, 5, 6},
				MultiModalFeatures: []fwkrequest.MultiModalFeature{
					{Modality: reqcommon.ModalityImage, Hash: imageHash, Offset: 4, Length: 6},
				},
			}}},
		},
	}
}

// A burst of requests carrying the same image shares one prefix group and must
// co-locate; the same placeholder tokens with a different image are a
// different prefix to the hasher, so each request stands alone and no replica
// is steered.
func TestProduce_MediaContentSeparatesBursts(t *testing.T) {
	for _, tc := range []struct {
		name       string
		firstHash  string
		secondHash string
		wantShared bool
	}{
		{name: "same image co-locates", firstHash: "image-a", secondHash: "image-a", wantShared: true},
		{name: "different image stands alone", firstHash: "image-a", secondHash: "image-b", wantShared: false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			p, err := newDataProducer(context.Background(), "burst", config{WindowDurationMs: 100, MaxPerReplica: unlimitedPerReplica, BlockSizeTokens: 4, MaxBatchSize: unlimitedBatchSize})
			require.NoError(t, err)

			endpoints := []fwksched.Endpoint{testEndpoint("pod1"), testEndpoint("pod2"), testEndpoint("pod3")}
			var first, second string
			var wg sync.WaitGroup
			wg.Add(2)
			go func() {
				defer wg.Done()
				err := p.Produce(context.Background(), mmTokenizedRequest(tc.firstHash), endpoints)
				assert.NoError(t, err)
				first = p.assignedReplica(t, endpoints)
			}()
			go func() {
				defer wg.Done()
				err := p.Produce(context.Background(), mmTokenizedRequest(tc.secondHash), endpoints)
				assert.NoError(t, err)
				second = p.assignedReplica(t, endpoints)
			}()
			wg.Wait()

			if tc.wantShared {
				assert.NotEmpty(t, first, "a shared image must group the burst")
				assert.Equal(t, first, second, "requests with the same image must co-locate on one replica")
			} else {
				assert.Empty(t, first, "a lone request in its group must not be steered")
				assert.Empty(t, second, "a lone request in its group must not be steered")
			}
		})
	}
}

func TestProduce_DoesNotRetainScopedEndpoints(t *testing.T) {
	t.Run("concurrent_batched_requests_reuse_scope_buffer", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			p, err := newDataProducer(t.Context(), "burst-race", config{
				WindowDurationMs: 20,
				MaxPerReplica:    unlimitedPerReplica,
				BlockSizeTokens:  4,
				MaxBatchSize:     unlimitedBatchSize,
			})
			require.NoError(t, err)
			datalayer.RegisterScopeSpecs([]plugin.Plugin{p})

			const samples = 8
			prompt := []uint32{1, 2, 3, 4, 5, 6, 7, 8}
			raws := make([][]fwksched.Endpoint, samples)
			errs := make([]error, samples)
			var wg sync.WaitGroup
			for i := range samples {
				wg.Add(1)
				go func(i int) {
					defer wg.Done()
					raw := []fwksched.Endpoint{
						testEndpoint("pod1"), testEndpoint("pod2"), testEndpoint("pod3"), testEndpoint("pod4"),
					}
					raws[i] = raw
					var scopeBuf datalayer.ScopeBuffer
					scoped, _ := scopeBuf.Scope(logr.Discard(), fwkrh.DataProducerExtensionPoint, p, raw)
					errs[i] = p.Produce(t.Context(), tokenizedRequest(prompt), scoped)
					// Immediately reuse the ScopeBuffer in place, as the next
					// sequential DataProducer in the director does.
					for range 10 {
						scopeBuf.Scope(logr.Discard(), fwkrh.DataProducerExtensionPoint, p, raw)
					}
				}(i)
			}
			wg.Wait()

			first := p.assignedReplica(t, raws[0])
			assert.NotEmpty(t, first)
			for i := range samples {
				require.NoError(t, errs[i])
				assert.Equal(t, first, p.assignedReplica(t, raws[i]))
			}
		})
	})

	t.Run("cancelled_request_reuses_scope_buffer_during_assignment", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			p, err := newDataProducer(t.Context(), "burst-cancel-race", config{
				WindowDurationMs: 20,
				MaxPerReplica:    unlimitedPerReplica,
				BlockSizeTokens:  4,
				MaxBatchSize:     unlimitedBatchSize,
			})
			require.NoError(t, err)
			datalayer.RegisterScopeSpecs([]plugin.Plugin{p})

			prompt := []uint32{1, 2, 3, 4, 5, 6, 7, 8}
			raw1 := []fwksched.Endpoint{testEndpoint("pod1"), testEndpoint("pod2")}
			raw2 := []fwksched.Endpoint{testEndpoint("pod1"), testEndpoint("pod2")}
			other := []fwksched.Endpoint{testEndpoint("other1"), testEndpoint("other2")}

			ctx1, cancel1 := context.WithCancel(t.Context())
			var scopeBuf1, scopeBuf2 datalayer.ScopeBuffer
			scoped1, _ := scopeBuf1.Scope(logr.Discard(), fwkrh.DataProducerExtensionPoint, p, raw1)
			scoped2, _ := scopeBuf2.Scope(logr.Discard(), fwkrh.DataProducerExtensionPoint, p, raw2)

			err1Ch := make(chan error, 1)
			go func() {
				err1Ch <- p.Produce(ctx1, tokenizedRequest(prompt), scoped1)
			}()
			synctest.Wait()

			err2Ch := make(chan error, 1)
			go func() {
				err2Ch <- p.Produce(t.Context(), tokenizedRequest(prompt), scoped2)
			}()
			synctest.Wait()

			// Model the interval after seal detaches the batch. Cancellation
			// can return while assign is still reading their candidates.
			p.mu.Lock()
			b := p.batch
			b.closed = true
			p.batch = nil
			p.mu.Unlock()

			cancel1()
			require.ErrorIs(t, <-err1Ch, context.Canceled)

			overwriteDone := make(chan struct{})
			go func() {
				defer close(overwriteDone)
				for range 50 {
					scopeBuf1.Scope(logr.Discard(), fwkrh.DataProducerExtensionPoint, p, other)
				}
			}()

			assign(b.entries, p.config.MaxPerReplica, p.config.MinColocateBlocks, p.config.BalanceBy == balanceByTokens)
			close(b.sealed)
			require.NoError(t, <-err2Ch)
			<-overwriteDone
			assert.NotEmpty(t, p.assignedReplica(t, raw2))
		})
	})
}
