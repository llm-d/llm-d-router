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

	"github.com/go-zeromq/zmq4"
	"github.com/stretchr/testify/require"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	events "github.com/llm-d/llm-d-router/pkg/kvevents"
)

func TestSharedCPUConfiguration(t *testing.T) {
	for _, tc := range []struct{ name, raw, want string }{
		{"missing_selector", `{"modelName":"model","chunkSizeTokens":256}`, "podLabelSelector"},
		{"missing_model", `{"podDiscoveryConfig":{"podLabelSelector":"cache=blue"},"chunkSizeTokens":256}`, "modelName"},
		{"invalid_minimum", `{"podDiscoveryConfig":{"podLabelSelector":"cache=blue"},"modelName":"model","chunkSizeTokens":16,"minLoadTokens":17}`, "minLoadTokens"},
		{"replay_is_not_snapshot", `{"podDiscoveryConfig":{"podLabelSelector":"cache=blue","snapshotSocketPort":5558},"modelName":"model","chunkSizeTokens":16}`, "socketPort"},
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

func TestSharedCPURejectsIncompleteStoresAndForeignRemovals(t *testing.T) {
	cfg := json.RawMessage(`{"podDiscoveryConfig":{"podLabelSelector":"cache=blue"},"modelName":"model","chunkSizeTokens":16}`)
	inst, err := SharedCPUFactory("pool", plugin.StrictDecoder(cfg), plugin.NewEppHandle(t.Context(), nil))
	require.NoError(t, err)
	src := inst.(*SharedCPU)
	c := &recordingConsumer{name: "index"}
	err = src.AddConsumer(c.TypedName(), c, 16)
	require.NoError(t, err)
	md := &fwkdl.EndpointMetadata{ID: fwkdl.ID{Name: "a"}, Address: "10.0.0.1", Port: "8000", NodeAddress: "127.0.0.1", Labels: map[string]string{"cache": "blue"}}
	require.NoError(t, src.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: fwkdl.NewEndpoint(md, nil)}))
	reader, ok := src.Reader(md, "model", 16)
	require.True(t, ok)
	source := events.EventSource{Endpoint: reader.Pool, ModelName: "model", Sequence: 1}
	placeholder := &events.BlockStoredEvent{DeviceTier: "CPU", BlockHashes: []uint64{1}}
	require.NoError(t, src.ProcessEvents(t.Context(), source, events.EventBatch{Events: []events.GenericEvent{placeholder}}))
	require.Zero(t, c.lastSequence())
	source.Sequence++
	removal := &events.BlockRemovedEvent{DeviceTier: "GPU", BlockHashes: []uint64{1}}
	require.NoError(t, src.ProcessEvents(t.Context(), source, events.EventBatch{Events: []events.GenericEvent{removal}}))
	require.Zero(t, c.lastSequence())
	version := src.Version()
	source.Sequence++
	require.NoError(t, src.ProcessEvents(t.Context(), source, events.EventBatch{Events: []events.GenericEvent{placeholder, &events.AllBlocksClearedEvent{}}}))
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
			cfg := json.RawMessage(`{"podDiscoveryConfig":{"podLabelSelector":"cache=blue"},"modelName":"model","chunkSizeTokens":16}`)
			inst, err := SharedCPUFactory("pool", plugin.StrictDecoder(cfg), plugin.NewEppHandle(ctx, nil))
			require.NoError(t, err)
			src := inst.(*SharedCPU)
			c := &recordingConsumer{name: "index"}
			err = src.AddConsumer(c.TypedName(), c, 16)
			require.NoError(t, err)
			a := &fwkdl.EndpointMetadata{ID: fwkdl.ID{Name: "a"}, Address: "10.0.0.1", Port: "8000", NodeAddress: "127.0.0.1", Labels: map[string]string{"cache": "blue"}}
			b := a.Clone()
			b.ID.Name, b.NodeAddress = "b", "127.0.0.2"
			for _, md := range []*fwkdl.EndpointMetadata{a, b} {
				require.NoError(t, src.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: fwkdl.NewEndpoint(md, nil)}))
			}
			reader, ok := src.Reader(a, "model", 16)
			require.True(t, ok)
			source := events.EventSource{Endpoint: reader.Pool, ModelName: "other", Sequence: 1}
			store := &events.BlockStoredEvent{DeviceTier: "CPU", Tokens: make([]uint32, 16), BlockSize: 16, BlockHashes: []uint64{1}}
			batch := events.EventBatch{Events: []events.GenericEvent{store, tt.event}}
			require.NoError(t, src.ProcessEvents(ctx, source, batch))
			_, ok = src.Reader(a, "model", 16)
			require.True(t, ok)
			source.ModelName = "model"
			version := src.Version()
			require.NoError(t, src.ProcessEvents(ctx, source, batch))
			_, ok = src.Reader(a, "model", 16)
			require.False(t, ok)
			require.Greater(t, src.Version(), version)
			require.NoError(t, src.ProcessEvents(ctx, source, events.EventBatch{Events: []events.GenericEvent{store}}))
			require.Zero(t, c.lastSequence())
			require.NoError(t, src.Reset(ctx, source))
			_, ok = src.Reader(a, "model", 16)
			require.False(t, ok)
			require.NoError(t, src.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventDelete, Endpoint: fwkdl.NewEndpoint(a, nil)}))
			require.NoError(t, src.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: fwkdl.NewEndpoint(a, nil)}))
			require.NoError(t, src.ProcessEvents(ctx, source, batch))
			fresh, ok := src.Reader(a, "model", 16)
			require.True(t, ok)
			require.NotEqual(t, reader.Pool, fresh.Pool)
			_, ok = src.Reader(b, "model", 16)
			require.True(t, ok)
		})
	}
}
