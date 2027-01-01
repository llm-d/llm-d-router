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
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/stretchr/testify/require"
	k8stypes "k8s.io/apimachinery/pkg/types"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/prefixhash"
)

const (
	benchBlockSize    = defaultBlockSizeTokens
	benchPromptBlocks = 512
	// benchSharedBlocks is the length of the system prompt shared by every
	// request in the sharedPrefix layout.
	benchSharedBlocks = 64
)

// benchTokens returns n token IDs derived from seed, distinct across seeds.
func benchTokens(seed uint32, n int) []uint32 {
	tokens := make([]uint32, n)
	for i := range tokens {
		tokens[i] = seed<<20 | uint32(i)
	}
	return tokens
}

// benchLayouts populate the indexer for a query prompt. Each returns the
// tokens of the query request.
var benchLayouts = map[string]func(p *dataProducer, pods []server) []uint32{
	// hotspot: every pod holds the whole query prompt.
	"hotspot": func(p *dataProducer, pods []server) []uint32 {
		query := benchTokens(1, benchPromptBlocks*benchBlockSize)
		hashes := benchHashes(p, query)
		for _, s := range pods {
			p.indexerInst.Add(hashes, s)
		}
		return query
	},
	// sharedPrefix: every pod holds a shared system prompt followed by its
	// own tail; the query shares only the system prompt.
	"sharedPrefix": func(p *dataProducer, pods []server) []uint32 {
		system := benchTokens(1, benchSharedBlocks*benchBlockSize)
		tailLen := (benchPromptBlocks - benchSharedBlocks) * benchBlockSize
		for i, s := range pods {
			prompt := append(append([]uint32{}, system...), benchTokens(uint32(100+i), tailLen)...)
			p.indexerInst.Add(benchHashes(p, prompt), s)
		}
		return append(append([]uint32{}, system...), benchTokens(2, tailLen)...)
	},
	// mixedDepth: pod i holds the first (i+1)/n of the query prompt, as in a
	// multi-turn conversation served at different turns by different pods.
	"mixedDepth": func(p *dataProducer, pods []server) []uint32 {
		query := benchTokens(1, benchPromptBlocks*benchBlockSize)
		hashes := benchHashes(p, query)
		for i, s := range pods {
			p.indexerInst.Add(hashes[:(i+1)*len(hashes)/len(pods)], s)
		}
		return query
	},
	// disjoint: every pod holds an unrelated prompt; the query misses at block 0.
	"disjoint": func(p *dataProducer, pods []server) []uint32 {
		for i, s := range pods {
			p.indexerInst.Add(benchHashes(p, benchTokens(uint32(100+i), benchPromptBlocks*benchBlockSize)), s)
		}
		return benchTokens(1, benchPromptBlocks*benchBlockSize)
	},
}

func benchHashes(p *dataProducer, tokens []uint32) []blockHash {
	req := &fwksched.InferenceRequest{TargetModel: "bench-model", Body: tokenizedBody(tokens)}
	return prefixhash.GetBlockHashes(context.Background(), req, benchBlockSize, p.resolveMaxBlocks(benchBlockSize))[0]
}

// benchPods returns n pods sized to the default LRU capacity and their
// endpoints.
func benchPods(n int) ([]server, []fwksched.Endpoint) {
	pods := make([]server, n)
	endpoints := make([]fwksched.Endpoint, n)
	for i := range pods {
		id := k8stypes.NamespacedName{Namespace: "default", Name: fmt.Sprintf("pod-%d", i)}
		pods[i] = server{ServerID: ServerID(id), NumOfGPUBlocks: defaultLRUCapacityPerServer}
		endpoints[i] = fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: id}, fwkdl.NewMetrics(), fwkdl.NewAttributes())
	}
	return pods, endpoints
}

func BenchmarkProduce(b *testing.B) {
	for _, layout := range []string{"hotspot", "sharedPrefix", "mixedDepth", "disjoint"} {
		for _, numPods := range []int{16, 96, 256} {
			b.Run(fmt.Sprintf("%s/pods=%d", layout, numPods), func(b *testing.B) {
				p, err := newDataProducer(b.Context(), ApproxPrefixCachePluginType, defaultConfig, testHandle())
				if err != nil {
					b.Fatal(err)
				}
				pods, endpoints := benchPods(numPods)
				query := benchLayouts[layout](p, pods)
				req := &fwksched.InferenceRequest{RequestID: "bench", TargetModel: "bench-model", Body: tokenizedBody(query)}

				b.ReportAllocs()
				for b.Loop() {
					if err := p.Produce(b.Context(), req, endpoints); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}

// BenchmarkProduceCrossSync compares Produce cost with cross-replica merge
// disabled, enabled with an empty peer window, enabled with a steady-state
// peer window already folded into peerMerged (the common hot-path case), and
// enabled with a changing window. Both churn cases reorder prompts, and
// syncOnContentChange also replaces one peer prompt.
func BenchmarkProduceCrossSync(b *testing.B) {
	const (
		numPods         = 96
		peerPrompts     = 4
		hashesPerPrompt = defaultLRUCapacityPerServer / peerPrompts // default window across 4 prompts
	)
	syncOn := true
	syncOff := false

	churnCfg := defaultConfig
	churnCfg.SyncCrossReplicaState = &syncOn
	churnCfg.AutoTune = false
	churnCfg.BlockSizeTokens = benchBlockSize

	type mode struct {
		name   string
		cfg    config
		handle plugin.Handle
		peers  bool

		churn         bool
		changeContent bool
	}
	modes := []mode{
		{
			name: "syncOff",
			cfg: func() config {
				c := defaultConfig
				c.SyncCrossReplicaState = &syncOff
				c.AutoTune = false
				c.BlockSizeTokens = benchBlockSize
				return c
			}(),
			handle: testHandle(),
		},
		{
			name: "syncOnEmpty",
			cfg: func() config {
				c := defaultConfig
				c.SyncCrossReplicaState = &syncOn
				c.AutoTune = false
				c.BlockSizeTokens = benchBlockSize
				return c
			}(),
			handle: testHandleWithSyncer(),
		},
		{
			name: "syncOnSteady",
			cfg: func() config {
				c := defaultConfig
				c.SyncCrossReplicaState = &syncOn
				c.AutoTune = false
				c.BlockSizeTokens = benchBlockSize
				return c
			}(),
			handle: testHandleWithSyncer(),
			peers:  true,
		},
		{name: "syncOnChurn", cfg: churnCfg, handle: testHandleWithSyncer(), churn: true},
		{name: "syncOnContentChange", cfg: churnCfg, handle: testHandleWithSyncer(), churn: true, changeContent: true},
	}

	for _, m := range modes {
		b.Run(fmt.Sprintf("%s/pods=%d", m.name, numPods), func(b *testing.B) {
			p, err := newDataProducer(b.Context(), ApproxPrefixCachePluginType, m.cfg, m.handle)
			if err != nil {
				b.Fatal(err)
			}
			pods, endpoints := benchPods(numPods)
			query := benchLayouts["sharedPrefix"](p, pods)
			req := &fwksched.InferenceRequest{RequestID: "bench", TargetModel: "bench-model", Body: tokenizedBody(query)}
			if m.peers {
				attachPeerWindow(endpoints, p, peerPrompts, hashesPerPrompt)
				// Warm peerMerged so the loop measures steady-state merge cost.
				if err := p.Produce(b.Context(), req, endpoints); err != nil {
					b.Fatal(err)
				}
			}
			var churnSets [2][]*attrprefix.PrefixHashSet
			if m.churn {
				churnSets = attachChurnWindows(endpoints, p, peerPrompts, hashesPerPrompt, m.changeContent)
				for i, ep := range endpoints {
					ep.Put(p.syncHashDK, churnSets[0][i])
				}
				if err := p.Produce(b.Context(), req, endpoints); err != nil {
					b.Fatal(err)
				}
			}

			b.ReportAllocs()
			round := 0
			for b.Loop() {
				if m.churn {
					round ^= 1
					for i, ep := range endpoints {
						ep.Put(p.syncHashDK, churnSets[round][i])
					}
				}
				if err := p.Produce(b.Context(), req, endpoints); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// BenchmarkReplicationAggregate measures the shared callback with snapshots prepared outside the loop.
func BenchmarkReplicationAggregate(b *testing.B) {
	for _, shape := range []struct{ prompts, hashes int }{{3906, 8}, {125, 250}, {250, 250}, {1000, 500}} {
		total := shape.prompts * shape.hashes
		b.Run(fmt.Sprintf("prompts=%d_hashes_per_prompt=%d", shape.prompts, shape.hashes), func(b *testing.B) {
			const endpoint = "bench"
			cfg := defaultConfig
			cfg.AutoTune = false
			cfg.BlockSizeTokens = benchBlockSize
			cfg.MaxSyncedTokens = total * cfg.BlockSizeTokens
			producer, err := newDataProducer(b.Context(), ApproxPrefixCachePluginType, cfg, testHandleWithSyncer())
			require.NoError(b, err)

			local := producer.recent
			peer := newRecentWindow(total)
			rng := rand.New(rand.NewPCG(1, 2))
			prompt := make([]blockHash, shape.hashes)
			for range shape.prompts {
				for i := range prompt {
					prompt[i] = blockHash(rng.Uint64())
				}
				local.record(endpoint, prompt)
				for i := range prompt {
					prompt[i] = blockHash(rng.Uint64())
				}
				peer.record(endpoint, prompt)
			}
			spec := producer.CrossReplicaState()
			localSet := spec.Read(endpoint).(*attrprefix.PrefixHashSet)
			peerSet := peer.sequenced(endpoint)

			b.Run("disjoint", func(b *testing.B) {
				values := []any{localSet, peerSet}
				// Selection runs newest first, but the importer needs the oldest prompt first.
				want := make([][]uint64, shape.prompts)
				for i := range want {
					source := []*attrprefix.PrefixHashSet{localSet, peerSet}[i%2]
					want[len(want)-1-i] = source.Prompts[shape.prompts-1-i/2]
				}
				var got *attrprefix.PrefixHashSet
				b.ReportAllocs()
				for b.Loop() {
					got = spec.Aggregate(values).(*attrprefix.PrefixHashSet)
				}
				require.Equal(b, want, got.Prompts)
			})

			b.Run("overlap", func(b *testing.B) {
				// Decoded peers have separate backing arrays even when prompts match.
				values := []any{localSet, localSet.Clone()}
				var got *attrprefix.PrefixHashSet
				b.ReportAllocs()
				for b.Loop() {
					got = spec.Aggregate(values).(*attrprefix.PrefixHashSet)
				}
				require.Equal(b, localSet.Prompts, got.Prompts)
			})
		})
	}
}

func attachPeerWindow(endpoints []fwksched.Endpoint, p *dataProducer, prompts, hashesPerPrompt int) {
	for i, ep := range endpoints {
		promptsU64 := make([][]uint64, prompts)
		for j := range promptsU64 {
			hashes := make([]uint64, hashesPerPrompt)
			for k := range hashes {
				hashes[k] = uint64(i+1)<<32 | uint64(j+1)<<16 | uint64(k+1)
			}
			promptsU64[j] = hashes
		}
		ep.Put(p.syncHashDK, &attrprefix.PrefixHashSet{Prompts: promptsU64})
	}
}

// Move the peer prompt from last to first so both cases invalidate the digest.
func attachChurnWindows(endpoints []fwksched.Endpoint, p *dataProducer, prompts, hashesPerPrompt int, changeContent bool) [2][]*attrprefix.PrefixHashSet {
	var sets [2][]*attrprefix.PrefixHashSet
	for i, ep := range endpoints {
		id := ep.GetMetadata().ID.String()
		local := make([][]uint64, prompts)
		for j := range local {
			hashes := make([]uint64, hashesPerPrompt)
			for k := range hashes {
				hashes[k] = uint64(i+1)<<32 | uint64(j+1)<<16 | uint64(k+1)
			}
			local[j] = hashes
			p.recent.record(id, uint64sToBlockHashes(hashes))
		}
		peer := make([]uint64, hashesPerPrompt)
		for k := range peer {
			peer[k] = uint64(i+1)<<32 | 0xffff<<16 | uint64(k+1)
		}
		forward := append(append([][]uint64{}, local...), peer)
		if changeContent {
			peer = slices.Clone(peer)
			for k := range peer {
				peer[k] ^= 1 << 63
			}
		}
		reverse := append([][]uint64{peer}, local...)
		sets[0] = append(sets[0], &attrprefix.PrefixHashSet{Prompts: forward})
		sets[1] = append(sets[1], &attrprefix.PrefixHashSet{Prompts: reverse})
	}
	return sets
}

func BenchmarkPeerImport(b *testing.B) {
	for _, shape := range []struct{ prompts, hashes int }{{defaultLRUCapacityPerServer, 1}, {3906, 8}, {125, 250}, {1000, 500}, {62500, 8}} {
		b.Run(fmt.Sprintf("prompts=%d_hashes_per_prompt=%d", shape.prompts, shape.hashes), func(b *testing.B) {
			cfg := defaultConfig
			cfg.AutoTune = false
			cfg.BlockSizeTokens = benchBlockSize
			cfg.MaxSyncedTokens = shape.prompts * shape.hashes * benchBlockSize
			id := importPodID.String()
			rng := rand.New(rand.NewPCG(1, 2))
			window := newRecentWindow(syncedHashBudget(cfg))
			peer := newRecentWindow(syncedHashBudget(cfg))
			record := func(w *recentWindow) {
				hashes := make([]blockHash, shape.hashes)
				for i := range hashes {
					hashes[i] = blockHash(rng.Uint64())
				}
				w.record(id, hashes)
			}
			for range shape.prompts {
				record(window)
				record(peer)
			}
			first := peer.sequenced(id)
			record(peer)
			slide := peer.sequenced(id)
			for range shape.prompts {
				record(peer)
			}
			local := window.sequenced(id)
			reversed := local.Clone().(*attrprefix.PrefixHashSet)
			slices.Reverse(reversed.Prompts)
			mixed := func(count int) (*attrprefix.PrefixHashSet, *attrprefix.PrefixHashSet) {
				initial := slide.Clone().(*attrprefix.PrefixHashSet)
				copy(initial.Prompts[:count], local.Prompts)
				updated := initial.Clone().(*attrprefix.PrefixHashSet)
				updated.Prompts[shape.prompts-1] = first.Prompts[0]
				return initial, updated
			}
			half, halfNext := mixed(shape.prompts / 2)
			sparse, sparseNext := mixed(shape.prompts - 1)
			require.Len(b, first.Prompts, shape.prompts)
			require.Len(b, slide.Prompts, shape.prompts)
			// Alternate prepared snapshots so each import sees a changed window.
			for _, tc := range []struct {
				name             string
				initial, updated *attrprefix.PrefixHashSet
			}{
				{"one_changed", first, slide},
				{"replace_all", first, peer.sequenced(id)},
				{"local_overlap", local, reversed},
				{"half_overlap", half, halfNext},
				{"one_nonlocal", sparse, sparseNext},
			} {
				b.Run(tc.name, func(b *testing.B) {
					h := testHandleWithSyncer()
					h.SetCrossReplicaSyncer(stubPeerReaderSyncer{})
					producer, err := newDataProducer(b.Context(), ApproxPrefixCachePluginType, cfg, h)
					require.NoError(b, err)
					registerImportEndpoint(b, producer)
					producer.recent = window
					ctx := b.Context()
					require.NoError(b, producer.ImportCrossReplica(ctx, id, tc.initial))
					next, prev := tc.updated, tc.initial
					b.ReportAllocs()
					for b.Loop() {
						if err := producer.ImportCrossReplica(ctx, id, next); err != nil {
							b.Fatal(err)
						}
						next, prev = prev, next
					}
				})
			}
		})
	}
}
