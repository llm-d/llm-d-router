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
		{"missing_selector", `{"sharedCPU":{"modelName":"model","chunkSizeTokens":256}}`, "podLabelSelector"},
		{"missing_model", `{"podDiscoveryConfig":{"podLabelSelector":"cache=blue"},"sharedCPU":{"chunkSizeTokens":256}}`, "modelName"},
		{"invalid_minimum", `{"podDiscoveryConfig":{"podLabelSelector":"cache=blue"},"sharedCPU":{"modelName":"model","chunkSizeTokens":16,"minLoadTokens":17}}`, "minLoadTokens"},
		{"replay_is_not_snapshot", `{"podDiscoveryConfig":{"podLabelSelector":"cache=blue","snapshotSocketPort":5558},"sharedCPU":{"modelName":"model","chunkSizeTokens":16}}`, "socketPort"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, err := Factory("pool", plugin.StrictDecoder(json.RawMessage(tc.raw)), plugin.NewEppHandle(t.Context(), nil))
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
        "sharedCPU":{"modelName":"model","chunkSizeTokens":256,"minLoadTokens":1}}`, pub.Addr().(*net.TCPAddr).Port)
	instance, err := Factory("pool", plugin.StrictDecoder(json.RawMessage(config)), plugin.NewEppHandle(ctx, nil))
	require.NoError(t, err)
	src := instance.(*Source)
	consumer := &recordingConsumer{name: "cache"}
	require.ErrorContains(t, src.AddConsumer(consumer.TypedName(), consumer), "sharedCPUEventsSourceRef")
	_, err = src.AddSharedCPUConsumer(consumer.TypedName(), consumer, 48)
	require.ErrorContains(t, err, "multiple")
	readers, err := src.AddSharedCPUConsumer(consumer.TypedName(), consumer, 16)
	require.NoError(t, err)
	md := &fwkdl.EndpointMetadata{ID: fwkdl.ID{Name: "a"}, Address: "10.0.0.1", Port: "8000", Labels: map[string]string{"cache": "blue"}}
	update := func(m *fwkdl.EndpointMetadata) {
		t.Helper()
		require.NoError(t, src.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: fwkdl.NewEndpoint(m, nil)}))
	}
	update(md)
	_, ok := readers.Reader(md, "model", 16)
	require.False(t, ok)
	md.NodeAddress = "127.0.0.1"
	update(md)
	a, ok := readers.Reader(md, "model", 16)
	require.True(t, ok)
	require.Equal(t, 16, a.BlocksPerChunk)
	require.Equal(t, 1, a.MinLoadBlocks)
	_, ok = readers.Reader(md, "wrong-model", 16)
	require.False(t, ok)
	moved := md.Clone()
	moved.NodeAddress = "127.0.0.2"
	_, ok = readers.Reader(moved, "model", 16)
	require.False(t, ok)
	stale := md.Clone()
	delete(stale.Labels, "cache")
	version := readers.Version()
	update(stale)
	require.Greater(t, readers.Version(), version)
	_, ok = readers.Reader(md, "model", 16)
	require.False(t, ok)
	update(md)
	b, ok := readers.Reader(md, "model", 16)
	require.True(t, ok)
	require.NotEqual(t, a.Pool, b.Pool)
}

func TestSharedCPURejectsIncompleteStores(t *testing.T) {
	cfg := json.RawMessage(`{"podDiscoveryConfig":{"podLabelSelector":"cache=blue"},"sharedCPU":{"modelName":"model","chunkSizeTokens":16}}`)
	inst, err := Factory("pool", plugin.StrictDecoder(cfg), plugin.NewEppHandle(t.Context(), nil))
	require.NoError(t, err)
	src := inst.(*Source)
	c := &recordingConsumer{name: "index"}
	readers, err := src.AddSharedCPUConsumer(c.TypedName(), c, 16)
	require.NoError(t, err)
	source := events.EventSource{Endpoint: "pool", ModelName: "model", Sequence: 1}
	placeholder := &events.BlockStoredEvent{DeviceTier: "CPU", BlockHashes: []uint64{1}}
	require.NoError(t, src.ProcessEvents(t.Context(), source, events.EventBatch{Events: []events.GenericEvent{placeholder}}))
	require.Zero(t, c.lastSequence())
	version := readers.Version()
	source.Sequence++
	require.NoError(t, src.ProcessEvents(t.Context(), source, events.EventBatch{Events: []events.GenericEvent{placeholder, &events.AllBlocksClearedEvent{}}}))
	require.Equal(t, source.Sequence, c.lastSequence())
	require.Greater(t, readers.Version(), version)
}
