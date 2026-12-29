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
	"errors"
	"runtime"
	"testing"
	"testing/synctest"
	"time"

	"github.com/stretchr/testify/require"

	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
)

func TestProduceSurvivorAffinityAtSeal(t *testing.T) {
	for _, tc := range []struct {
		name       string
		wantBlocks []int
	}{
		{"before_detach", []int{0}},
		{"after_detach", []int{2}},
		{"racing_seal", []int{0, 2}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				cfg := defaultConfig
				cfg.BlockSizeTokens = 4
				p, err := newDataProducer(t.Context(), "burst", cfg)
				require.NoError(t, err)
				ctx, cancel := context.WithCancel(t.Context())
				defer cancel()
				tokens := []uint32{1, 2, 3, 4, 5, 6, 7, 8}
				survivor := []fwksched.Endpoint{testEndpoint("pod1")}
				survivorDone := make(chan error, 1)
				peerDone := make(chan error, 1)
				go func() {
					peerDone <- p.Produce(ctx, tokenizedRequest(tokens), []fwksched.Endpoint{testEndpoint("pod1")})
				}()
				synctest.Wait()
				go func() { survivorDone <- p.Produce(t.Context(), tokenizedRequest(tokens), survivor) }()
				synctest.Wait()

				p.mu.Lock()
				batch := p.batch
				enrolled := len(batch.entries)
				p.mu.Unlock()
				require.Equal(t, 2, enrolled)

				switch tc.name {
				case "before_detach":
					cancel()
					require.ErrorIs(t, <-peerDone, context.Canceled)
					p.seal(batch)
				case "after_detach":
					require.True(t, p.detach(batch))
					cancel()
					require.ErrorIs(t, <-peerDone, context.Canceled)
					p.finish(batch)
				case "racing_seal":
					cancel()
					go p.seal(batch)
					require.ErrorIs(t, <-peerDone, context.Canceled)
				}
				require.NoError(t, <-survivorDone)
				value, ok := survivor[0].Get(p.dk)
				require.True(t, ok)
				require.Contains(t, tc.wantBlocks, value.(*attrprefix.PrefixCacheMatchInfo).MatchBlocks())
			})
		})
	}
}

func BenchmarkProduceCohort(b *testing.B) {
	const cohort = 1000
	for _, tc := range []struct {
		name     string
		canceled int
	}{
		{"none", 0},
		{"moderate", 250},
		{"heavy", 750},
	} {
		b.Run(tc.name, func(b *testing.B) {
			cfg := defaultConfig
			cfg.BlockSizeTokens = 4
			p, err := newDataProducer(b.Context(), "burst", cfg)
			require.NoError(b, err)
			type call struct {
				ctx    context.Context
				cancel context.CancelFunc
				pods   []fwksched.Endpoint
				done   chan error
			}
			calls := make([]call, cohort)
			request := tokenizedRequest([]uint32{1, 2, 3, 4, 5, 6, 7, 8})
			b.ReportAllocs()
			for b.Loop() {
				// Start with an open batch so Produce never arms a window timer.
				// This iteration alone controls when the batch seals.
				cohortBatch := &batch{sealed: make(chan struct{})}
				p.mu.Lock()
				p.batch = cohortBatch
				p.mu.Unlock()

				for i := range calls {
					ctx, cancel := context.WithCancel(b.Context())
					calls[i] = call{ctx, cancel, []fwksched.Endpoint{testEndpoint("pod1"), testEndpoint("pod2")}, make(chan error, 1)}
				}
				for _, call := range calls {
					go func() { call.done <- p.Produce(call.ctx, request, call.pods) }()
				}

				deadline := time.Now().Add(5 * time.Second)
				for {
					p.mu.Lock()
					ready := len(cohortBatch.entries) == cohort
					p.mu.Unlock()
					if ready {
						break
					}
					if time.Now().After(deadline) {
						b.Fatal("timed out waiting for cohort to enroll")
					}
					runtime.Gosched()
				}

				for _, call := range calls[:tc.canceled] {
					call.cancel()
				}
				for _, call := range calls[:tc.canceled] {
					if err := <-call.done; !errors.Is(err, context.Canceled) {
						b.Fatalf("canceled Produce returned %v", err)
					}
				}
				p.seal(cohortBatch)
				for _, call := range calls[tc.canceled:] {
					if err := <-call.done; err != nil {
						b.Fatal(err)
					}
					call.cancel()
				}
			}
		})
	}
}

func TestProduceCompactsCanceledRequestsOnAdmission(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		cfg := defaultConfig
		cfg.MaxBatchSize = 4
		cfg.BlockSizeTokens = 4
		p, err := newDataProducer(t.Context(), "burst", cfg)
		require.NoError(t, err)

		enqueue := func(ctx context.Context, tokens []uint32) (fwksched.Endpoint, <-chan error) {
			pod := testEndpoint("pod1")
			done := make(chan error, 1)
			go func() { done <- p.Produce(ctx, tokenizedRequest(tokens), []fwksched.Endpoint{pod}) }()
			synctest.Wait()
			return pod, done
		}
		shared := []uint32{1, 2, 3, 4}
		other := []uint32{5, 6, 7, 8}
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		_, first := enqueue(ctx, other)
		survivor, done := enqueue(t.Context(), shared)
		_, second := enqueue(ctx, other)
		_, third := enqueue(ctx, other)
		cancel()
		for _, result := range []<-chan error{first, second, third} {
			require.ErrorIs(t, <-result, context.Canceled)
		}

		peer, peerDone := enqueue(t.Context(), shared)
		// Check before seal, which would otherwise hide skipped compaction.
		p.mu.Lock()
		occupied := len(p.batch.entries)
		p.mu.Unlock()
		require.Equal(t, 2, occupied)

		_, a := enqueue(t.Context(), other)
		_, b := enqueue(t.Context(), other)
		err = p.Produce(t.Context(), tokenizedRequest(other), []fwksched.Endpoint{testEndpoint("pod1")})
		require.ErrorContains(t, err, "maxBatchSize 4 reached")
		for _, result := range []<-chan error{done, peerDone, a, b} {
			require.NoError(t, <-result)
		}
		for _, pod := range []fwksched.Endpoint{survivor, peer} {
			value, ok := pod.Get(p.dk)
			require.True(t, ok)
			require.Equal(t, 1, value.(*attrprefix.PrefixCacheMatchInfo).MatchBlocks())
		}
	})
}

func TestProduceReleasesCanceledPayloadBeforeSeal(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		p, err := newDataProducer(t.Context(), "burst", defaultConfig)
		require.NoError(t, err)
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		done := make(chan error, 1)
		pod := testEndpoint("pod1")
		go func() {
			done <- p.Produce(ctx, tokenizedRequest(make([]uint32, defaultConfig.BlockSizeTokens)), []fwksched.Endpoint{pod})
		}()
		synctest.Wait()
		b := p.batch
		require.Len(t, b.entries, 1)
		require.NotEmpty(t, b.entries[0].hashes)
		require.NotEmpty(t, b.entries[0].candidates)

		cancel()
		require.ErrorIs(t, <-done, context.Canceled)
		require.Zero(t, b.live)
		require.Nil(t, b.entries[0].hashes)
		require.Nil(t, b.entries[0].candidates)

		p.seal(b)
		require.Empty(t, b.entries)
		require.Nil(t, b.entries[:1][0])
		_, ok := pod.Get(p.dk)
		require.False(t, ok)
	})
}
