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
	"encoding/binary"
	"encoding/json"
	"fmt"
	"net"
	"strings"
	"testing"
	"time"

	"github.com/alicebob/miniredis/v2"
	"github.com/go-zeromq/zmq4"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/vmihailenco/msgpack/v5"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	srckvevents "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/kvevents"
	"github.com/llm-d/llm-d-router/pkg/kvcache"
	"github.com/llm-d/llm-d-router/pkg/kvevents"
)

// The pool publishes on one socket even when the engines have separate ranks.
// A and C have a GPU prefix. Only A and B can read the pool.
func TestSharedCPUDiscoveryAndProduce(t *testing.T) {
	for _, tt := range []struct {
		name                               string
		grouped                            bool
		minimum, gpu, prompt, wantA, wantB int
	}{
		{"offload_aligned", true, 0, 16, 513, 32, 32},
		{"offload_sub_chunk", true, 256, 17, 513, 17, 32},
		{"mp_sub_chunk", false, 1, 17, 513, 32, 32},
		{"offload_aligned_boundary", true, 0, 16, 512, 31, 31},
		{"offload_sub_chunk_boundary", true, 256, 17, 512, 17, 31},
		{"mp_sub_chunk_boundary", false, 1, 17, 512, 31, 31},
		{"offload_two_chunk_boundary", true, 256, 17, 768, 47, 47},
		{"mp_two_chunk_boundary", false, 1, 17, 768, 47, 47},
	} {
		t.Run(tt.name, func(t *testing.T) {
			handle, engines := newHandle(t)
			ctx := handle.Context()
			pub := zmq4.NewPub(ctx)
			require.NoError(t, pub.Listen("tcp://127.0.0.1:0"))
			defer pub.Close()
			port := pub.Addr().(*net.TCPAddr).Port
			cfg := fmt.Sprintf(`{
      "podDiscoveryConfig":{"podLabelSelector":"cache=blue","socketPort":%d},
      "modelName":"model","chunkSizeTokens":256,"minLoadTokens":%d
    }`, port, tt.minimum)
			source, err := srckvevents.SharedCPUFactory("pools", json.NewDecoder(strings.NewReader(cfg)), handle)
			require.NoError(t, err)
			handle.AddPlugin("pools", source)
			pools := source.(*srckvevents.SharedCPU)
			instance, err := PluginFactory("cache", json.NewDecoder(strings.NewReader(`{
      "kvEventsSourceRef":"events","sharedCPUEventsSourceRef":"pools",
      "tokenProcessorConfig":{"blockSizeTokens":16}
    }`)), handle)
			require.NoError(t, err)
			producer := instance.(*Producer)
			req := tokenizedRequest("shared", tt.prompt)
			req.TargetModel = "model"
			tokens := req.Body.TokenizedRequest.Prompts[0].TokenIDs
			endpoints := make([]scheduling.Endpoint, 0, 3)
			for i, name := range []string{"a", "b", "c"} {
				md := newEndpoint(name, "10.0.0.1").GetMetadata()
				md.RankByHeader, md.RankIndex = true, i+1
				md.NodeAddress = "127.0.0.1"
				if name != "c" {
					md.Labels = map[string]string{"cache": "blue"}
				}
				ep := scheduling.NewEndpoint(md, nil, nil)
				endpoints = append(endpoints, ep)
				event := fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: fwkdl.NewEndpoint(md, nil)}
				require.NoError(t, pools.Extract(ctx, event))
				require.NoError(t, pools.Extract(ctx, event))
				if name != "b" {
					hashes := make([]uint64, tt.gpu)
					for j := range hashes {
						hashes[j] = uint64(j + 1)
					}
					store := &kvevents.BlockStoredEvent{BlockHashes: hashes, Tokens: tokens[:tt.gpu*16], BlockSize: 16, DeviceTier: "gpu"}
					require.NoError(t, engines.ProcessEvents(ctx, kvevents.EventSource{Endpoint: srckvevents.PodIdentifier(md), ModelName: "model"}, kvevents.EventBatch{Events: []kvevents.GenericEvent{store}}))
				}
			}
			state, err := pools.DumpState()
			require.NoError(t, err)
			require.Contains(t, string(state), `"totalSubscribers":1`)
			var seq uint64
			send := func(c *assert.CollectT, events ...any) {
				payload, err := msgpack.Marshal([]any{1.0, events, nil})
				require.NoError(c, err)
				seq++
				require.NoError(c, pub.Send(zmq4.NewMsgFrom([]byte("kv@node-a@model"), binary.BigEndian.AppendUint64(nil, seq), payload)))
			}
			store := func(hash int64, parent any, start int) map[string]any {
				event := map[string]any{"type": "BlockStored", "block_hashes": []int64{hash}, "parent_block_hash": parent,
					"token_ids": tokens[start : start+256], "block_size": 256, "medium": "CPU"}
				if tt.grouped {
					event["group_idx"] = 0
					event["kv_cache_spec_kind"] = "full_attention"
				}
				return event
			}
			stores := []any{store(101, nil, 0), store(102, int64(101), 256)}
			if tt.prompt == 768 {
				stores = append(stores, store(103, int64(102), 512))
			}
			check := func(c require.TestingT, wantA, wantB, wantC int) {
				require.NoError(c, producer.Produce(ctx, req, endpoints))
				for i, want := range []int{wantA, wantB, wantC} {
					raw, ok := endpoints[i].Get(producer.dk)
					require.True(c, ok)
					info := raw.(*attrprefix.PrefixCacheMatchInfo)
					require.Equal(c, want, info.ConfirmedCachedBlockCount(), "candidate %d", i)
					require.Equal(c, want, info.CachedBlockCount())
					require.Equal(c, tt.prompt/16, info.TotalBlocks())
					require.NotContains(c, info.CachedBlocksByTier(), kvcache.CPUTier)
				}
			}
			warm := func(wantB int) {
				t.Helper()
				require.EventuallyWithT(t, func(c *assert.CollectT) {
					send(c, stores...)
					check(c, tt.wantA, wantB, tt.gpu)
				}, 5*time.Second, 20*time.Millisecond)
			}
			// The vLLM adapter emits only unscoped clears. Inject tier-specific
			// events after the subscriber's initial reset and before wire traffic.
			require.Eventually(t, func() bool { return pools.Version() > 0 }, time.Second, time.Millisecond)
			reader, ok := pools.Reader(endpoints[0].GetMetadata(), "model", 16)
			require.True(t, ok)
			publisher := kvevents.EventSource{Endpoint: reader.Pool, ModelName: "model"}
			apply := func(event kvevents.GenericEvent) {
				t.Helper()
				require.NoError(t, pools.ProcessEvents(ctx, publisher, kvevents.EventBatch{Events: []kvevents.GenericEvent{event}}))
			}
			apply(&kvevents.BlockStoredEvent{DeviceTier: "CPU", BlockHashes: []uint64{100}, Tokens: tokens[:256], BlockSize: 256})
			check(t, tt.gpu, 16, tt.gpu)
			version := pools.Version()
			apply(&kvevents.AllBlocksClearedEvent{DeviceTier: "GPU"})
			check(t, tt.gpu, 16, tt.gpu)
			require.Equal(t, version, pools.Version())
			clearCPU := &kvevents.AllBlocksClearedEvent{DeviceTier: "CPU"}
			apply(clearCPU)
			require.Equal(t, "CPU", clearCPU.DeviceTier)
			require.Greater(t, pools.Version(), version)
			check(t, tt.gpu, 0, tt.gpu)

			warm(tt.wantB)
			require.EventuallyWithT(t, func(c *assert.CollectT) {
				eviction := map[string]any{"type": "BlockRemoved", "block_hashes": []int64{101}, "medium": "CPU"}
				if tt.grouped {
					eviction["group_idx"] = 0
				}
				send(c, eviction)
				check(c, tt.wantA, 0, tt.gpu)
			}, 5*time.Second, 20*time.Millisecond)
			require.NoError(t, pools.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventDelete, Endpoint: fwkdl.NewEndpoint(endpoints[1].GetMetadata(), nil)}))
			check(t, tt.wantA, 0, tt.gpu)
			// A lost eviction invalidates the remaining suffix. Private GPU entries survive.
			seq += 5
			require.EventuallyWithT(t, func(c *assert.CollectT) {
				send(c, map[string]any{"type": "BlockRemoved", "block_hashes": []int64{999}, "medium": "CPU"})
				check(c, tt.gpu, 0, tt.gpu)
			}, 5*time.Second, 20*time.Millisecond)
			warm(0)
			require.EventuallyWithT(t, func(c *assert.CollectT) {
				send(c, map[string]any{"type": "AllBlocksCleared"})
				check(c, tt.gpu, 0, tt.gpu)
			}, 5*time.Second, 20*time.Millisecond)
			warm(0)
			require.NoError(t, pub.Close())
			require.EventuallyWithT(t, func(c *assert.CollectT) {
				check(c, tt.gpu, 0, tt.gpu)
			}, 5*time.Second, 20*time.Millisecond)
			require.NoError(t, pools.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventDelete, Endpoint: fwkdl.NewEndpoint(endpoints[0].GetMetadata(), nil)}))
			state, err = pools.DumpState()
			require.NoError(t, err)
			require.Contains(t, string(state), `"totalSubscribers":0`)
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
        "podDiscoveryConfig":{"podLabelSelector":"cache=blue"},
        "modelName":"model","chunkSizeTokens":256
    }`)), handle)
	require.NoError(t, err)
	handle.AddPlugin("pools", pools)
	for _, tt := range []struct{ name, raw, want string }{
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
		"podDiscoveryConfig":{"podLabelSelector":"cache=blue"},
		"modelName":"model","chunkSizeTokens":256,"minLoadTokens":16
	}`)), handle)
	require.NoError(t, err)
	handle.AddPlugin("pools", pools)
	_, err = PluginFactory("precise", json.NewDecoder(strings.NewReader(`{
		"kvEventsSourceRef":"events","sharedCPUEventsSourceRef":"pools",
		"speculativeIndexing":true,"tokenProcessorConfig":{"blockSizeTokens":16}
	}`)), handle)
	require.NoError(t, err)
}
