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

package kvevents

import (
	"encoding/json"
	"fmt"
	"net"
	"testing"
	"time"

	"github.com/go-zeromq/zmq4"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/require"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/kvcache/metrics"
	events "github.com/llm-d/llm-d-router/pkg/kvevents"
)

func TestSharedCPUConfiguration(t *testing.T) {
	for _, tc := range []struct{ name, raw, want string }{
		{"missing_selector", `{"modelName":"model","chunkSizeTokens":256}`, "podLabelSelector"},
		{"missing_port", `{"podDiscoveryConfig":{"podLabelSelector":"cache=blue"},"modelName":"model","chunkSizeTokens":16}`, "socketPort"},
		{"narrow_topic", `{"topicFilter":"kv@node","podDiscoveryConfig":{"podLabelSelector":"cache=blue","socketPort":15557},"modelName":"model","chunkSizeTokens":16}`, "topicFilter"},
		{"engine_rank_lookup", `{"podDiscoveryConfig":{"podLabelSelector":"cache=blue","socketPort":15557,"grpcBasePort":50051},"modelName":"model","chunkSizeTokens":16}`, "grpcBasePort"},
		{"missing_model", `{"podDiscoveryConfig":{"podLabelSelector":"cache=blue","socketPort":15557},"chunkSizeTokens":256}`, "modelName"},
		{"invalid_minimum", `{"podDiscoveryConfig":{"podLabelSelector":"cache=blue","socketPort":15557},"modelName":"model","chunkSizeTokens":16,"minLoadTokens":17}`, "minLoadTokens"},
		{"same_port", `{"podDiscoveryConfig":{"podLabelSelector":"cache=blue","socketPort":5557,"snapshotSocketPort":5557},"modelName":"model","chunkSizeTokens":16}`, "snapshotSocketPort"},
		{"invalid_snapshot_port", `{"podDiscoveryConfig":{"podLabelSelector":"cache=blue","socketPort":15557,"snapshotSocketPort":65536},"modelName":"model","chunkSizeTokens":16}`, "snapshotSocketPort"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, err := SharedCPUFactory("pool", plugin.StrictDecoder(json.RawMessage(tc.raw)), plugin.NewEppHandle(t.Context(), nil))
			require.ErrorContains(t, err, tc.want)
		})
	}
}

func TestSharedCPUReaderLifecycle(t *testing.T) {
	ctx := t.Context()
	pub := zmq4.NewPub(ctx)
	require.NoError(t, pub.Listen("tcp://127.0.0.1:0"))
	defer pub.Close()
	config := fmt.Sprintf(`{"podDiscoveryConfig":{"socketPort":%d,"podLabelSelector":"cache=blue"},
        "modelName":"model","chunkSizeTokens":256,"minLoadTokens":1}`, pub.Addr().(*net.TCPAddr).Port)
	instance, err := SharedCPUFactory("pool", plugin.StrictDecoder(json.RawMessage(config)), plugin.NewEppHandle(ctx, nil))
	require.NoError(t, err)
	src := instance.(*SharedCPU)
	consumer := &recordingConsumer{name: "cache"}
	registrar := &recordingRegistrar{}
	require.NoError(t, src.RegisterDependencies(registrar))
	require.Len(t, registrar.registrations, 1)
	require.Same(t, src, registrar.registrations[0].Extractor)
	require.Equal(t, SharedCPUPluginType, registrar.registrations[0].Owner.Type)
	err = src.AddConsumer(consumer.TypedName(), consumer, 48)
	require.ErrorContains(t, err, "multiple")
	err = src.AddConsumer(consumer.TypedName(), consumer, 16)
	require.NoError(t, err)
	md := &fwkdl.EndpointMetadata{ID: fwkdl.ID{Name: "a"}, Address: "10.0.0.1", Port: "8000", Labels: map[string]string{"cache": "blue"}}
	update := func(m *fwkdl.EndpointMetadata) {
		t.Helper()
		require.NoError(t, src.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: fwkdl.NewEndpoint(m, nil)}))
	}
	update(md)
	_, ok := src.Reader(md, "model", 16)
	require.False(t, ok)
	md.NodeAddress = "127.0.0.1"
	update(md)
	a, ok := src.Reader(md, "model", 16)
	require.True(t, ok)
	require.Equal(t, 16, a.BlocksPerChunk)
	require.Equal(t, 1, a.MinLoadBlocks)
	_, ok = src.Reader(md, "wrong-model", 16)
	require.False(t, ok)
	moved := md.Clone()
	moved.NodeAddress = "127.0.0.2"
	_, ok = src.Reader(moved, "model", 16)
	require.False(t, ok)
	replaced := md.Clone()
	replaced.Address = "10.0.0.2"
	_, ok = src.Reader(replaced, "model", 16)
	require.False(t, ok)
	stale := md.Clone()
	delete(stale.Labels, "cache")
	version := src.Version()
	update(stale)
	require.Greater(t, src.Version(), version)
	_, ok = src.Reader(md, "model", 16)
	require.False(t, ok)
	update(md)
	b, ok := src.Reader(md, "model", 16)
	require.True(t, ok)
	require.NotEqual(t, a.Pool, b.Pool)
}

func newPoolSubscription(t *testing.T, c *recordingConsumer) (*SharedCPU, *fwkdl.EndpointMetadata, events.EventSource) {
	t.Helper()
	ctx := t.Context()
	pub := zmq4.NewPub(ctx)
	require.NoError(t, pub.Listen("tcp://127.0.0.1:0"))
	t.Cleanup(func() { _ = pub.Close() })
	port := pub.Addr().(*net.TCPAddr).Port
	cfg := fmt.Sprintf(`{"podDiscoveryConfig":{"podLabelSelector":"cache=blue","socketPort":%d},"modelName":"model","chunkSizeTokens":16}`, port)
	inst, err := SharedCPUFactory("pool", plugin.StrictDecoder(json.RawMessage(cfg)), plugin.NewEppHandle(ctx, nil))
	require.NoError(t, err)
	src := inst.(*SharedCPU)
	require.NoError(t, src.AddConsumer(c.TypedName(), c, 16))
	md := &fwkdl.EndpointMetadata{ID: fwkdl.ID{Name: "a"}, Address: "10.0.0.1", Port: "8000", NodeAddress: "127.0.0.1", Labels: map[string]string{"cache": "blue"}}
	require.NoError(t, src.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: fwkdl.NewEndpoint(md, nil)}))
	reader, ok := src.Reader(md, "model", 16)
	require.True(t, ok)
	require.Eventually(t, func() bool { return src.Version() > 0 }, 5*time.Second, time.Millisecond)
	return src, md, events.EventSource{Endpoint: reader.Pool, ModelName: "model", Sequence: 1}
}

func TestSharedCPURepeatedDiscoveryKeepsSubscription(t *testing.T) {
	src, md, source := newPoolSubscription(t, &recordingConsumer{name: "index"})
	version := src.Version()
	require.NoError(t, src.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: fwkdl.NewEndpoint(md, nil)}))
	reader, ok := src.Reader(md, "model", 16)
	require.True(t, ok)
	require.Equal(t, source.Endpoint, reader.Pool)
	require.Equal(t, version, src.Version())
}

func TestSharedCPUCountsIgnoredMedia(t *testing.T) {
	c := &recordingConsumer{name: "index"}
	src, _, source := newPoolSubscription(t, c)
	for _, tt := range []struct {
		name, reason string
		event        events.GenericEvent
	}{
		{"missing_store_medium", "pool_store_medium_mismatch", &events.BlockStoredEvent{}},
		{"gpu_store", "pool_store_medium_mismatch", &events.BlockStoredEvent{DeviceTier: "GPU"}},
		{"gpu_removal", "pool_removal_medium_mismatch", &events.BlockRemovedEvent{DeviceTier: "GPU"}},
		{"gpu_clear", "pool_clear_medium_mismatch", &events.AllBlocksClearedEvent{DeviceTier: "GPU"}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			dropped := metrics.EventsDropped.WithLabelValues("shared-cpu/pool/127.0.0.1", tt.reason)
			before := testutil.ToFloat64(dropped)
			require.NoError(t, src.ProcessEvents(t.Context(), source, events.EventBatch{Events: []events.GenericEvent{tt.event}}))
			require.Equal(t, before+1, testutil.ToFloat64(dropped))
			require.Zero(t, c.lastSequence())
		})
	}
}

func TestSharedCPURejectsIncompleteStoresAndForeignRemovals(t *testing.T) {
	c := &recordingConsumer{name: "index"}
	src, md, source := newPoolSubscription(t, c)
	tokens := make([]uint32, 16)
	hashes := []uint64{1}
	for _, tt := range []struct {
		name, reason string
		store        events.BlockStoredEvent
	}{
		{name: "hash_only", reason: "hash_only", store: events.BlockStoredEvent{BlockSize: 16, BlockHashes: hashes}},
		{name: "partial_chunk", reason: "partial_chunk", store: events.BlockStoredEvent{Tokens: tokens[:8], BlockSize: 8, BlockHashes: hashes}},
		{name: "zero_size", reason: "invalid_block_layout", store: events.BlockStoredEvent{Tokens: tokens, BlockHashes: hashes}},
		{name: "partial_block", reason: "invalid_block_layout", store: events.BlockStoredEvent{Tokens: tokens, BlockSize: 15, BlockHashes: hashes}},
		{name: "hash_count", reason: "invalid_block_layout", store: events.BlockStoredEvent{Tokens: tokens, BlockSize: 16}},
		{name: "lora_id", reason: "lora", store: events.BlockStoredEvent{Tokens: tokens, BlockSize: 16, BlockHashes: hashes, LoraID: new(int)}},
		{name: "lora_name", reason: "lora", store: events.BlockStoredEvent{Tokens: tokens, BlockSize: 16, BlockHashes: hashes, LoraName: new(string)}},
		{name: "mm_mask", reason: "mm_mask", store: events.BlockStoredEvent{Tokens: tokens, BlockSize: 16, BlockHashes: hashes, MaskMMTokens: true}},
		{name: "lookahead", reason: "lookahead", store: events.BlockStoredEvent{Tokens: tokens, BlockSize: 16, BlockHashes: hashes, LookaheadToken: new(uint32)}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			store := &tt.store
			store.DeviceTier = "CPU"
			skipped := metrics.KVEventStoresSkipped.WithLabelValues("unknown", tt.reason)
			before := testutil.ToFloat64(skipped)
			require.NoError(t, src.ProcessEvents(t.Context(), source, events.EventBatch{Events: []events.GenericEvent{store}}))
			require.Zero(t, c.lastSequence())
			require.Equal(t, before+1, testutil.ToFloat64(skipped))
		})
	}
	group := 1
	foreign := events.EventBatch{Events: []events.GenericEvent{
		&events.BlockStoredEvent{DeviceTier: "GPU", GroupIdx: &group},
		&events.BlockRemovedEvent{DeviceTier: "GPU", GroupIdx: &group},
		&events.BlockRemovedEvent{DeviceTier: "GPU", BlockHashes: []uint64{1}},
	}}
	require.NoError(t, src.ProcessEvents(t.Context(), source, foreign))
	require.Zero(t, c.lastSequence())
	_, ok := src.Reader(md, "model", 16)
	require.True(t, ok)
	version := src.Version()
	source.Sequence++
	placeholder := &events.BlockStoredEvent{DeviceTier: "CPU", BlockHashes: []uint64{1}}
	require.NoError(t, src.ProcessEvents(t.Context(), source, events.EventBatch{Events: []events.GenericEvent{placeholder, &events.AllBlocksClearedEvent{}}}))
	require.Equal(t, source.Sequence, c.lastSequence())
	require.Greater(t, src.Version(), version)
}

func TestSharedCPUConsumerPanicInvalidatesMatch(t *testing.T) {
	c := &recordingConsumer{name: "index", panics: true}
	src, _, source := newPoolSubscription(t, c)
	version := src.Version()
	store := &events.BlockStoredEvent{DeviceTier: "CPU", Tokens: make([]uint32, 16), BlockSize: 16, BlockHashes: []uint64{1}}
	require.NoError(t, src.ProcessEvents(t.Context(), source, events.EventBatch{Events: []events.GenericEvent{store}}))
	require.Equal(t, source.Sequence, c.lastSequence())
	require.Greater(t, src.Version(), version)
}

func TestSharedCPURejectsMixedGroups(t *testing.T) {
	group := 1
	for _, tt := range []struct {
		name  string
		event events.GenericEvent
	}{
		{"other_group", &events.BlockStoredEvent{DeviceTier: "CPU", GroupIdx: &group}},
		{"sliding_window", &events.BlockStoredEvent{DeviceTier: "CPU", KVCacheSpecKind: events.KVCacheSpecKindSlidingWindow}},
		{"group_removal", &events.BlockRemovedEvent{DeviceTier: "CPU", GroupIdx: &group}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			ctx := t.Context()
			c := &recordingConsumer{name: "index"}
			src, a, source := newPoolSubscription(t, c)
			b := a.Clone()
			b.ID.Name, b.NodeAddress = "b", "127.0.0.2"
			require.NoError(t, src.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: fwkdl.NewEndpoint(b, nil)}))
			source.ModelName = "other"
			mismatch := metrics.EventsDropped.WithLabelValues("shared-cpu/pool/127.0.0.1", "pool_model_mismatch")
			before := testutil.ToFloat64(mismatch)
			store := &events.BlockStoredEvent{DeviceTier: "CPU", Tokens: make([]uint32, 16), BlockSize: 16, BlockHashes: []uint64{1}}
			batch := events.EventBatch{Events: []events.GenericEvent{store, tt.event}}
			require.NoError(t, src.ProcessEvents(ctx, source, batch))
			require.Equal(t, before+1, testutil.ToFloat64(mismatch))
			_, ok := src.Reader(a, "model", 16)
			require.True(t, ok)
			source.ModelName = "model"
			disabled := metrics.EventsDropped.WithLabelValues("shared-cpu/pool/127.0.0.1", "unsupported_pool_layout")
			count := testutil.ToFloat64(disabled)
			version := src.Version()
			require.NoError(t, src.ProcessEvents(ctx, source, batch))
			_, ok = src.Reader(a, "model", 16)
			require.False(t, ok)
			require.Greater(t, src.Version(), version)
			require.NoError(t, src.ProcessEvents(ctx, source, events.EventBatch{Events: []events.GenericEvent{store}}))
			require.Zero(t, c.lastSequence())
			require.Equal(t, count+1, testutil.ToFloat64(disabled))
			require.NoError(t, src.Reset(ctx, source))
			_, ok = src.Reader(a, "model", 16)
			require.False(t, ok)
			require.NoError(t, src.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventDelete, Endpoint: fwkdl.NewEndpoint(a, nil)}))
			require.NoError(t, src.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: fwkdl.NewEndpoint(a, nil)}))
			require.NoError(t, src.ProcessEvents(ctx, source, batch))
			fresh, ok := src.Reader(a, "model", 16)
			require.True(t, ok)
			require.NotEqual(t, source.Endpoint, fresh.Pool)
			_, ok = src.Reader(b, "model", 16)
			require.True(t, ok)
		})
	}
}
