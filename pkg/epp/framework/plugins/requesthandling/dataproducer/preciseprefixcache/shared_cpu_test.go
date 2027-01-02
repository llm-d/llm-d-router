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

package preciseprefixcache

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"net"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/alicebob/miniredis/v2"
	"github.com/go-zeromq/zmq4"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/vmihailenco/msgpack/v5"
	"k8s.io/apimachinery/pkg/util/sets"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	srckvevents "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/kvevents"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/prefixmetrics"
	"github.com/llm-d/llm-d-router/pkg/kvcache"
	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
	"github.com/llm-d/llm-d-router/pkg/kvevents"
)

// Ranks A and C have a GPU prefix. Only A and B can read the pool.
type poolFixture struct {
	producer  *Producer
	pools     *srckvevents.SharedCPU
	req       *scheduling.InferenceRequest
	endpoints []scheduling.Endpoint
	pub       zmq4.Socket
	seq       uint64
}

func newPoolFixture(t *testing.T, minimum, gpu, prompt int) *poolFixture {
	t.Helper()
	handle, engines := newHandle(t)
	ctx := handle.Context()
	pub := zmq4.NewPub(ctx)
	require.NoError(t, pub.Listen("tcp://127.0.0.1:0"))
	t.Cleanup(func() { _ = pub.Close() })
	cfg := fmt.Sprintf(`{
 "podDiscoveryConfig":{"podLabelSelector":"cache=blue","socketPort":%d},
 "modelName":"model","chunkSizeTokens":256,"minLoadTokens":%d
 }`, pub.Addr().(*net.TCPAddr).Port, minimum)
	source, err := srckvevents.SharedCPUFactory("pools", json.NewDecoder(strings.NewReader(cfg)), handle)
	require.NoError(t, err)
	handle.AddPlugin("pools", source)
	instance, err := PluginFactory("cache", json.NewDecoder(strings.NewReader(`{
 "kvEventsSourceRef":"events","sharedCPUEventsSourceRef":"pools",
 "tokenProcessorConfig":{"blockSizeTokens":16}
 }`)), handle)
	require.NoError(t, err)
	h := &poolFixture{producer: instance.(*Producer), pools: source.(*srckvevents.SharedCPU), req: tokenizedRequest("shared", prompt), pub: pub}
	h.req.TargetModel = "model"
	tokens := h.req.Body.TokenizedRequest.Prompts[0].TokenIDs
	hashes := make([]uint64, gpu)
	for i := range hashes {
		hashes[i] = uint64(i + 1)
	}
	for i, name := range []string{"a", "b", "c"} {
		md := newEndpoint(name, "10.0.0.1").GetMetadata()
		md.RankByHeader, md.RankIndex = true, i+1
		md.NodeAddress = "127.0.0.1"
		if name != "c" {
			md.Labels = map[string]string{"cache": "blue"}
		}
		h.endpoints = append(h.endpoints, scheduling.NewEndpoint(md, nil, nil))
		event := fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: fwkdl.NewEndpoint(md, nil)}
		require.NoError(t, h.pools.Extract(ctx, event))
		if name != "b" {
			store := &kvevents.BlockStoredEvent{BlockHashes: hashes, Tokens: tokens[:gpu*16], BlockSize: 16, DeviceTier: "gpu"}
			require.NoError(t, engines.ProcessEvents(ctx, kvevents.EventSource{Endpoint: srckvevents.PodIdentifier(md), ModelName: "model"}, kvevents.EventBatch{Events: []kvevents.GenericEvent{store}}))
		}
	}
	require.Eventually(t, func() bool { return h.pools.Version() > 0 && slices.Contains(pub.(zmq4.Topics).Topics(), "kv@") }, 5*time.Second, 10*time.Millisecond)
	return h
}

func (h *poolFixture) send(t *testing.T, events ...any) {
	t.Helper()
	payload, err := msgpack.Marshal([]any{1.0, events, nil})
	require.NoError(t, err)
	h.seq++
	require.NoError(t, h.pub.Send(zmq4.NewMsgFrom([]byte("kv@node-a@model"), binary.BigEndian.AppendUint64(nil, h.seq), payload)))
}

func (h *poolFixture) warm(t *testing.T, grouped bool) {
	t.Helper()
	tokens := h.req.Body.TokenizedRequest.Prompts[0].TokenIDs
	var parent any
	stores := make([]any, 0, len(tokens)/256)
	for i := range len(tokens) / 256 {
		hash := int64(101 + i)
		event := map[string]any{"type": "BlockStored", "block_hashes": []int64{hash}, "parent_block_hash": parent,
			"token_ids": tokens[256*i : 256*(i+1)], "block_size": 256, "medium": "CPU"}
		if grouped {
			event["group_idx"] = 0
			event["kv_cache_spec_kind"] = "full_attention"
		}
		stores = append(stores, event)
		parent = hash
	}
	h.send(t, stores...)
}

func (h *poolFixture) evictFirst(t *testing.T, grouped bool) {
	t.Helper()
	removal := map[string]any{"type": "BlockRemoved", "block_hashes": []int64{101}, "medium": "CPU"}
	if grouped {
		removal["group_idx"] = 0
	}
	h.send(t, removal)
}

func (h *poolFixture) check(t *testing.T, wantA, wantB, wantC int) {
	t.Helper()
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		require.NoError(c, h.producer.Produce(t.Context(), h.req, h.endpoints))
		for i, want := range []int{wantA, wantB, wantC} {
			raw, ok := h.endpoints[i].Get(h.producer.dk)
			require.True(c, ok)
			info := raw.(*attrprefix.PrefixCacheMatchInfo)
			require.Equal(c, want, info.ConfirmedCachedBlockCount(), "rank %d", i+1)
			require.Equal(c, want, info.CachedBlockCount())
			require.Equal(c, len(h.req.Body.TokenizedRequest.Prompts[0].TokenIDs)/16, info.TotalBlocks())
			require.NotContains(c, info.CachedBlocksByTier(), kvcache.CPUTier)
		}
	}, 5*time.Second, 10*time.Millisecond)
}

func (h *poolFixture) detach(t *testing.T, i int) {
	t.Helper()
	require.NoError(t, h.pools.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventDelete, Endpoint: fwkdl.NewEndpoint(h.endpoints[i].GetMetadata(), nil)}))
}

func TestSharedCPUDiscoveryAndProduce(t *testing.T) {
	for _, tt := range []struct {
		name                               string
		grouped                            bool
		minimum, gpu, prompt, wantA, wantB int
	}{
		{name: "offload_aligned", grouped: true, gpu: 16, prompt: 513, wantA: 32, wantB: 32},
		{name: "offload_sub_chunk", grouped: true, minimum: 256, gpu: 17, prompt: 513, wantA: 17, wantB: 32},
		{name: "mp_sub_chunk", minimum: 1, gpu: 17, prompt: 513, wantA: 32, wantB: 32},
		{name: "offload_aligned_boundary", grouped: true, gpu: 16, prompt: 512, wantA: 31, wantB: 31},
		{name: "offload_sub_chunk_boundary", grouped: true, minimum: 256, gpu: 17, prompt: 512, wantA: 17, wantB: 31},
		{name: "mp_sub_chunk_boundary", minimum: 1, gpu: 17, prompt: 512, wantA: 31, wantB: 31},
		{name: "offload_two_chunk_boundary", grouped: true, minimum: 256, gpu: 17, prompt: 768, wantA: 47, wantB: 47},
		{name: "mp_two_chunk_boundary", minimum: 1, gpu: 17, prompt: 768, wantA: 47, wantB: 47},
	} {
		t.Run(tt.name, func(t *testing.T) {
			h := newPoolFixture(t, tt.minimum, tt.gpu, tt.prompt)
			h.warm(t, tt.grouped)
			h.check(t, tt.wantA, tt.wantB, tt.gpu)
			h.evictFirst(t, tt.grouped)
			h.check(t, tt.wantA, 0, tt.gpu)
			raw, ok := h.endpoints[0].Get(h.producer.dk)
			require.True(t, ok)
			tiers := raw.(*attrprefix.PrefixCacheMatchInfo).CachedBlocksByTier()
			require.Equal(t, tt.gpu, tiers[kvcache.GPUTier])
			end, loaded := tiers[kvcache.NodeCPUTier]
			require.Equal(t, tt.wantA > tt.gpu, loaded)
			require.Equal(t, tt.wantA, max(tt.gpu, end))
		})
	}
}

// What the chosen endpoint can load from its node's pool is a restore, like a
// hit in its own CPU tier.
func TestSharedCPUGPUMiss(t *testing.T) {
	prefixmetrics.Register()
	h := newPoolFixture(t, 0, 16, 513)
	h.warm(t, true)
	h.check(t, 32, 32, 16)

	want := map[string]float64{
		// The other two ranks hold the first 16 blocks in GPU memory.
		prefixmetrics.GPUMissPlacementLowerTier: 256,
		prefixmetrics.GPUMissLowerTier:          256,
		prefixmetrics.GPUMissNotPicked:          0,
	}
	// Every fixture's producer has the same name, so its counters go on.
	for reason := range want {
		want[reason] += gpuMissTokens(t, "cache", reason)
	}
	require.NoError(t, h.producer.PreRequest(t.Context(), h.req, primaryWithScored("default", h.endpoints[1], h.endpoints...)))
	for reason, tokens := range want {
		assert.Equal(t, tokens, gpuMissTokens(t, "cache", reason), reason)
	}
}

func TestSharedCPUTierClear(t *testing.T) {
	h := newPoolFixture(t, 1, 17, 513)
	reader, ok := h.pools.Reader(h.endpoints[0].GetMetadata(), "model", 16)
	require.True(t, ok)
	publisher := kvevents.EventSource{Endpoint: reader.Pool, ModelName: "model"}
	// The vLLM wire adapter emits only unscoped clears.
	apply := func(event kvevents.GenericEvent) {
		t.Helper()
		require.NoError(t, h.pools.ProcessEvents(t.Context(), publisher, kvevents.EventBatch{Events: []kvevents.GenericEvent{event}}))
	}
	tokens := h.req.Body.TokenizedRequest.Prompts[0].TokenIDs
	apply(&kvevents.BlockStoredEvent{DeviceTier: "CPU", BlockHashes: []uint64{100}, Tokens: tokens[:256], BlockSize: 256})
	h.check(t, 17, 16, 17)
	version := h.pools.Version()
	apply(&kvevents.AllBlocksClearedEvent{DeviceTier: "GPU"})
	h.check(t, 17, 16, 17)
	require.Equal(t, version, h.pools.Version())
	clearCPU := &kvevents.AllBlocksClearedEvent{DeviceTier: "CPU"}
	apply(clearCPU)
	require.Equal(t, "CPU", clearCPU.DeviceTier)
	require.Greater(t, h.pools.Version(), version)
	h.check(t, 17, 0, 17)
}

func TestSharedCPURepeatedStoreThenRemoval(t *testing.T) {
	h := newPoolFixture(t, 1, 17, 513)
	h.warm(t, false)
	h.check(t, 32, 32, 17)
	h.seq--
	h.warm(t, false)
	h.evictFirst(t, false)
	h.check(t, 32, 0, 17)
}

func TestSharedCPUGap(t *testing.T) {
	h := newPoolFixture(t, 1, 17, 513)
	h.warm(t, false)
	h.check(t, 32, 32, 17)
	h.seq += 5
	h.send(t, map[string]any{"type": "BlockRemoved", "block_hashes": []int64{999}, "medium": "CPU"})
	h.check(t, 17, 0, 17)
	h.warm(t, false)
	h.check(t, 32, 32, 17)
}

func TestSharedCPUWireClear(t *testing.T) {
	h := newPoolFixture(t, 1, 17, 513)
	h.warm(t, false)
	h.check(t, 32, 32, 17)
	h.send(t, map[string]any{"type": "AllBlocksCleared"})
	h.check(t, 17, 0, 17)
}

func TestSharedCPUDisconnect(t *testing.T) {
	h := newPoolFixture(t, 1, 17, 513)
	h.warm(t, false)
	h.check(t, 32, 32, 17)
	require.NoError(t, h.pub.Close())
	h.check(t, 17, 0, 17)
}

func TestSharedCPUDetach(t *testing.T) {
	h := newPoolFixture(t, 1, 17, 513)
	state, err := h.pools.DumpState()
	require.NoError(t, err)
	require.Contains(t, string(state), `"totalSubscribers":1`)
	h.warm(t, false)
	h.check(t, 32, 32, 17)
	h.detach(t, 1)
	h.check(t, 32, 0, 17)
	h.detach(t, 0)
	h.check(t, 17, 0, 17)
	state, err = h.pools.DumpState()
	require.NoError(t, err)
	require.Contains(t, string(state), `"totalSubscribers":0`)
}

type observingIndexer struct {
	kvCacheIndexer
	onSharedMatch func()
}

func (o observingIndexer) MatchBlockKeysWithSharedCPU(ctx context.Context, keys []kvblock.BlockHash, servable int, candidates sets.Set[string], readers map[string]kvcache.SharedCPUReader) (map[string]kvcache.PodMatch, error) {
	matches, err := o.kvCacheIndexer.MatchBlockKeysWithSharedCPU(ctx, keys, servable, candidates, readers)
	o.onSharedMatch()
	return matches, err
}

func TestSharedCPUDetachDuringMatch(t *testing.T) {
	h := newPoolFixture(t, 1, 17, 513)
	h.warm(t, false)
	h.check(t, 32, 32, 17)
	called := false
	h.producer.kvCacheIndexer = observingIndexer{h.producer.kvCacheIndexer, func() { called = true; h.detach(t, 0) }}
	require.NoError(t, h.producer.Produce(t.Context(), h.req, h.endpoints))
	require.True(t, called)
	for i, want := range []int{17, 0, 17} {
		raw, ok := h.endpoints[i].Get(h.producer.dk)
		require.True(t, ok)
		require.Equal(t, want, raw.(*attrprefix.PrefixCacheMatchInfo).ConfirmedCachedBlockCount())
	}
}

func TestSharedCPURequestIsolation(t *testing.T) {
	salted := tokenizedRequest("salted", 513)
	salted.Body.TokenizedRequest.CacheSalt = "private"
	for _, req := range []*scheduling.InferenceRequest{salted, mmRequest("image", 513)} {
		t.Run(req.RequestID, func(t *testing.T) {
			h := newPoolFixture(t, 1, 17, 513)
			req.TargetModel = "model"
			h.producer.kvCacheIndexer = observingIndexer{h.producer.kvCacheIndexer, func() { t.Error("shared lookup for isolated request") }}
			require.NoError(t, h.producer.Produce(t.Context(), req, h.endpoints))
		})
	}
}

func TestRedisIndexWithoutSharedCPU(t *testing.T) {
	server := miniredis.RunT(t)
	handle, _ := newHandle(t)
	raw := fmt.Sprintf(`{
		"kvEventsSourceRef":"events",
		"indexerConfig":{"kvBlockIndexConfig":{"redisConfig":{"address":%q}}}
	}`, server.Addr())
	_, err := PluginFactory("precise", json.NewDecoder(strings.NewReader(raw)), handle)
	require.NoError(t, err)
	require.Positive(t, server.TotalConnectionCount())
}

func TestSharedCPURejectsAmbiguousEngineIdentity(t *testing.T) {
	server := miniredis.RunT(t)
	handle, _ := newHandle(t)
	pools, err := srckvevents.SharedCPUFactory("pools", json.NewDecoder(strings.NewReader(`{
        "podDiscoveryConfig":{"podLabelSelector":"cache=blue","socketPort":15557},
        "modelName":"model","chunkSizeTokens":256
    }`)), handle)
	require.NoError(t, err)
	handle.AddPlugin("pools", pools)
	for _, tt := range []struct{ name, raw, want string }{
		{"null_backend", `{"sharedCPUEventsSourceRef":"pools","indexerConfig":{"kvCacheBackendConfigs":[null]}}`, "null entries"},
		{"missing_weight", `{"sharedCPUEventsSourceRef":"pools","indexerConfig":{"kvCacheBackendConfigs":[{"name":"gpu","weight":1}]}}`, "positive node_cpu weight"},
		{"zero_weight", `{"sharedCPUEventsSourceRef":"pools","indexerConfig":{"kvCacheBackendConfigs":[{"name":"node_cpu","weight":0}]}}`, "positive node_cpu weight"},
		{"negative_override", `{"sharedCPUEventsSourceRef":"pools","indexerConfig":{"kvCacheBackendConfigs":[{"name":"node_cpu","weight":1},{"name":"NODE_CPU","weight":-1}]}}`, "positive node_cpu weight"},
		{"speculative_multi_block_minimum", `{"kvEventsSourceRef":"events","sharedCPUEventsSourceRef":"pools","speculativeIndexing":true,"tokenProcessorConfig":{"blockSizeTokens":16}}`, "speculativeIndexing"},
		{
			"redis_index",
			fmt.Sprintf(`{"kvEventsSourceRef":"events","sharedCPUEventsSourceRef":"pools","indexerConfig":{"kvBlockIndexConfig":{"redisConfig":{"address":%q}}}}`, server.Addr()),
			"sharedCPUEventsSourceRef cannot be used with indexerConfig.kvBlockIndexConfig.redisConfig",
		},
		{"global", `{"kvEventsConfig":{"zmqEndpoint":"tcp://127.0.0.1:0"},"sharedCPUEventsSourceRef":"pools"}`, "per-endpoint"},
		{"disabled_discovery", `{"kvEventsConfig":{"discoverPods":false},"sharedCPUEventsSourceRef":"pools"}`, "per-endpoint"},
		{"engine_source_as_pool", `{"sharedCPUEventsSourceRef":"events"}`, "not an instance of *kvevents.SharedCPU"},
		{"pool_as_engine_source", `{"kvEventsSourceRef":"pools"}`, "not an instance of *kvevents.Source"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			_, err := PluginFactory("precise", json.NewDecoder(strings.NewReader(tt.raw)), handle)
			require.ErrorContains(t, err, tt.want)
		})
	}
	require.Zero(t, server.TotalConnectionCount())
}

func TestSharedCPUSpeculativeSingleBlockMinimum(t *testing.T) {
	handle, _ := newHandle(t)
	pools, err := srckvevents.SharedCPUFactory("pools", json.NewDecoder(strings.NewReader(`{
		"podDiscoveryConfig":{"podLabelSelector":"cache=blue","socketPort":15557},
		"modelName":"model","chunkSizeTokens":256,"minLoadTokens":16
	}`)), handle)
	require.NoError(t, err)
	handle.AddPlugin("pools", pools)
	_, err = PluginFactory("precise", json.NewDecoder(strings.NewReader(`{
		"kvEventsSourceRef":"events","sharedCPUEventsSourceRef":"pools",
		"indexerConfig":{"kvCacheBackendConfigs":[{"name":"gpu","weight":1},{"name":"NODE_CPU","weight":0.7}]},
 "speculativeIndexing":true,"tokenProcessorConfig":{"blockSizeTokens":16}
	}`)), handle)
	require.NoError(t, err)
}
