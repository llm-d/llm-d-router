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

package loadsnapshot

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"testing"
	"time"

	"github.com/go-zeromq/zmq4"
	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	k8stypes "k8s.io/apimachinery/pkg/types"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrloadsnapshot "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/loadsnapshot"
	sourcenotifications "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/notifications"
)

func reserveFreeTCPPort(t *testing.T) int {
	t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	port := ln.Addr().(*net.TCPAddr).Port
	require.NoError(t, ln.Close())
	return port
}

func startTestPubSocket(t *testing.T, port int) zmq4.Socket {
	t.Helper()
	pub := zmq4.NewPub(t.Context())
	require.NoError(t, pub.Listen(fmt.Sprintf("tcp://127.0.0.1:%d", port)))
	t.Cleanup(func() {
		_ = pub.Close()
	})
	return pub
}

type recordingRegistrar struct {
	regs []fwkdl.PendingRegistration
}

func (r *recordingRegistrar) Register(reg fwkdl.PendingRegistration) error {
	r.regs = append(r.regs, reg)
	return nil
}

func TestSourceEndToEndRankOffsetSidecarMetricsHostAndDynamicAttribute(t *testing.T) {
	// Bind publisher on socketPort + 1 to verify rankIndex offset calculation.
	port := reserveFreeTCPPort(t)
	pub := startTestPubSocket(t, port)
	socketPort := port - 1

	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()

	src, err := NewSource(ctx, "sglang-push", Config{
		SocketPort:   socketPort,
		StalenessTTL: &metav1.Duration{Duration: 5 * time.Second},
	})
	require.NoError(t, err)
	src.cfg.reconnectMin = 20 * time.Millisecond
	src.cfg.reconnectMax = 100 * time.Millisecond

	// Use K8s-shaped EndpointMetadata where MetricsHost points to an unrelated
	// sidecar IP/port; load-snapshot-source must dial Address, never MetricsHost.
	ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
		ID:          k8stypes.NamespacedName{Namespace: "default", Name: "prefill-rank1"},
		Address:     "127.0.0.1",
		Port:        "8000",
		MetricsHost: "198.51.100.99:9090",
		RankIndex:   1,
	}, fwkdl.NewMetrics())

	require.NoError(t, src.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}))

	// Before any frame arrives, DynamicAttribute resolves to absent (not found).
	schedEP := fwksched.NewEndpoint(ep.GetMetadata(), ep.GetMetrics(), ep.GetAttributes())
	_, ok := attrloadsnapshot.Peek(schedEP, src.loadSnapshotDataKey)
	assert.False(t, ok, "cold endpoint must report no LoadSnapshot before first frame")

	// Publish frame seq=10 until subscriber completes ZMQ handshake.
	frame10 := buildLoadStatFrames(t, 10, []any{
		"LoadStat", int64(3), int64(5), int64(2000), int64(10000), int64(1),
		int64(8192), int64(12000), int64(128), int64(300000), int64(6000000),
	})
	require.Eventually(t, func() bool {
		_ = pub.Send(zmq4.NewMsgFrom(frame10...))
		snap, found := attrloadsnapshot.Peek(schedEP, src.loadSnapshotDataKey)
		return found && snap.Sequence == 10
	}, 5*time.Second, 25*time.Millisecond)

	snap, found := attrloadsnapshot.Peek(schedEP, src.loadSnapshotDataKey)
	require.True(t, found)
	assert.Equal(t, int64(3), snap.RunningReqs)
	assert.Equal(t, int64(5), snap.WaitingReqs)
	assert.Equal(t, int64(8192), snap.WaitingUncachedTokens)
	assert.InDelta(t, 0.20, snap.KVCacheUsage, 1e-9)
	assert.True(t, snap.FreshAt(time.Now()))

	// Duplicate sequence (seq=10 == lastSeq) must be dropped and counted.
	beforeDupDrop := testutil.ToFloat64(src.metrics.dropDuplicateSeq)
	frameDup := buildLoadStatFrames(t, 10, []any{
		"LoadStat", int64(99), int64(99), int64(99), int64(100), int64(1), int64(99999),
	})
	require.NoError(t, pub.Send(zmq4.NewMsgFrom(frameDup...)))
	require.Eventually(t, func() bool {
		return testutil.ToFloat64(src.metrics.dropDuplicateSeq) > beforeDupDrop
	}, 2*time.Second, 10*time.Millisecond)
	stillTen, ok := attrloadsnapshot.Peek(schedEP, src.loadSnapshotDataKey)
	require.True(t, ok)
	assert.Equal(t, int64(8192), stillTen.WaitingUncachedTokens)

	// Next sequence (seq=11) updates live through the same DynamicAttribute.
	frame11 := buildLoadStatFrames(t, 11, []any{
		"LoadStat", int64(4), int64(1), int64(3000), int64(10000), int64(1), int64(1024),
	})
	require.Eventually(t, func() bool {
		_ = pub.Send(zmq4.NewMsgFrom(frame11...))
		s, ok := attrloadsnapshot.Peek(schedEP, src.loadSnapshotDataKey)
		return ok && s.Sequence == 11
	}, 5*time.Second, 25*time.Millisecond)

	snap11, ok := attrloadsnapshot.Peek(schedEP, src.loadSnapshotDataKey)
	require.True(t, ok)
	assert.Equal(t, int64(1024), snap11.WaitingUncachedTokens)

	// Engine restart sequence rollback to seq=2 (even if seq 0/1 were dropped by
	// ZMQ slow-joiner) must be accepted cleanly with strictly monotonic ObservedAt.
	frameRestart := buildLoadStatFrames(t, 2, []any{
		"LoadStat", int64(0), int64(0), int64(100), int64(10000), int64(1), int64(0),
	})
	require.Eventually(t, func() bool {
		_ = pub.Send(zmq4.NewMsgFrom(frameRestart...))
		s, ok := attrloadsnapshot.Peek(schedEP, src.loadSnapshotDataKey)
		return ok && s.Sequence == 2
	}, 5*time.Second, 25*time.Millisecond)

	snapRestart, ok := attrloadsnapshot.Peek(schedEP, src.loadSnapshotDataKey)
	require.True(t, ok)
	assert.True(t, snapRestart.ObservedAt.After(snap11.ObservedAt))

	// DumpState reflects the live endpoint with zmqPort and omits raw IP addresses.
	rawState, err := src.DumpState()
	require.NoError(t, err)
	assert.NotContains(t, string(rawState), "127.0.0.1")
	var state sourceDebugState
	require.NoError(t, json.Unmarshal(rawState, &state))
	assert.Equal(t, socketPort, state.SocketPort)
	assert.Equal(t, 1, state.TotalEndpoints)
	assert.Equal(t, int64(port), state.Endpoints[0].ZMQPort)
	assert.Equal(t, uint64(2), state.Endpoints[0].LastSequence)
	assert.True(t, state.Endpoints[0].Fresh)

	// EventDelete cancels subscriber and clears DynamicAttribute immediately.
	require.NoError(t, src.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventDelete, Endpoint: ep}))
	_, ok = attrloadsnapshot.Peek(schedEP, src.loadSnapshotDataKey)
	assert.False(t, ok)
	src.mu.Lock()
	assert.Empty(t, src.subs)
	src.mu.Unlock()

	cancel()
	src.wg.Wait()
}

func TestSourceLifecyclePointerIdentityAndLabelSelector(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()

	src, err := NewSource(ctx, "selector-src", Config{
		SocketPort:       reserveFreeTCPPort(t),
		PodLabelSelector: "llm-d.ai/engine-type=sglang",
	})
	require.NoError(t, err)
	src.cfg.reconnectMin = time.Hour // avoid noisy dial loops in lifecycle test

	// Non-matching endpoint is ignored.
	vllmEP := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
		ID:      k8stypes.NamespacedName{Namespace: "default", Name: "vllm-0"},
		Address: "127.0.0.1",
		Labels:  map[string]string{"llm-d.ai/engine-type": "vllm"},
	}, fwkdl.NewMetrics())
	require.NoError(t, src.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: vllmEP}))
	src.mu.Lock()
	assert.Empty(t, src.subs)
	src.mu.Unlock()

	// Matching endpoint added, then replaced with a new pointer under the same ID.
	oldEP := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
		ID:      k8stypes.NamespacedName{Namespace: "default", Name: "sglang-0"},
		Address: "127.0.0.1",
		Labels:  map[string]string{"llm-d.ai/engine-type": "sglang"},
	}, fwkdl.NewMetrics())
	newEP := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
		ID:      k8stypes.NamespacedName{Namespace: "default", Name: "sglang-0"},
		Address: "127.0.0.1",
		Labels:  map[string]string{"llm-d.ai/engine-type": "sglang"},
	}, fwkdl.NewMetrics())

	require.NoError(t, src.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: oldEP}))
	require.NoError(t, src.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: newEP}))

	// Delayed EventDelete for oldEP must NOT remove newEP's subscriber.
	require.NoError(t, src.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventDelete, Endpoint: oldEP}))
	src.mu.Lock()
	sub, exists := src.subs[newEP.GetMetadata().ID]
	src.mu.Unlock()
	require.True(t, exists)
	assert.Same(t, newEP, sub.endpoint)

	// EventDelete for current pointer cleans up.
	require.NoError(t, src.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventDelete, Endpoint: newEP}))
	src.mu.Lock()
	assert.Empty(t, src.subs)
	src.mu.Unlock()

	cancel()
	src.wg.Wait()
}

func TestFactoryProducesRegisterDependenciesAndMetrics(t *testing.T) {
	reg := prometheus.NewRegistry()
	handle := fwkplugin.NewEppHandle(t.Context(), nil, fwkplugin.WithMetricsRecorder(reg))

	raw := json.RawMessage(`{"socketPort":5561,"stalenessTTL":"3s"}`)
	pl, err := Factory("push-src", fwkplugin.StrictDecoder(raw), handle)
	require.NoError(t, err)
	src, ok := pl.(*Source)
	require.True(t, ok)

	assert.Equal(t, fwkplugin.TypedName{Type: attrloadsnapshot.LoadSnapshotSourceType, Name: "push-src"}, src.TypedName())
	assert.Contains(t, src.Produces(), attrloadsnapshot.LoadSnapshotDataKey.WithNonEmptyProducerName("push-src"))

	registrar := &recordingRegistrar{}
	require.NoError(t, src.RegisterDependencies(registrar))
	require.Len(t, registrar.regs, 1)
	assert.Equal(t, sourcenotifications.EndpointNotificationSourceType, registrar.regs[0].SourceType)
	assert.Same(t, src, registrar.regs[0].Extractor)

	// Second instance on same registry tolerates AlreadyRegisteredError.
	_, err = Factory("push-src-2", fwkplugin.StrictDecoder(raw), handle)
	require.NoError(t, err)

	src.metrics.activeSubscribers.Set(0)
	families, err := reg.Gather()
	require.NoError(t, err)
	names := make(map[string]bool, len(families))
	for _, mf := range families {
		names[mf.GetName()] = true
	}
	assert.True(t, names["llm_d_epp_load_snapshot_source_active_subscribers"])
}

func TestNewSourceInvalidConfig(t *testing.T) {
	invalidConfigs := []struct {
		name string
		cfg  Config
	}{
		{name: "zero_socket_port", cfg: Config{}},
		{name: "negative_socket_port", cfg: Config{SocketPort: -1}},
		{name: "socket_port_too_large", cfg: Config{SocketPort: 70000}},
		{name: "non_positive_staleness_ttl", cfg: Config{SocketPort: 5561, StalenessTTL: &metav1.Duration{Duration: 0}}},
		{name: "invalid_label_selector", cfg: Config{SocketPort: 5561, PodLabelSelector: "a===b"}},
	}
	for _, tc := range invalidConfigs {
		t.Run(tc.name, func(t *testing.T) {
			_, cfgErr := NewSource(t.Context(), "bad", tc.cfg)
			require.Error(t, cfgErr)
		})
	}
}

func TestSourceContextCancellationExitsSubscribersCleanly(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	src, err := NewSource(ctx, "cancel-src", Config{SocketPort: reserveFreeTCPPort(t)})
	require.NoError(t, err)
	src.cfg.reconnectMin = 10 * time.Millisecond
	src.cfg.reconnectMax = 50 * time.Millisecond

	ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
		ID:      k8stypes.NamespacedName{Namespace: "default", Name: "ep-cancel"},
		Address: "127.0.0.1",
	}, fwkdl.NewMetrics())
	require.NoError(t, src.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}))
	assert.InDelta(t, 1.0, testutil.ToFloat64(src.metrics.activeSubscribers), 1e-9)

	cancel()

	done := make(chan struct{})
	go func() {
		src.wg.Wait()
		close(done)
	}()
	select {
	case <-done:
	case <-time.After(3 * time.Second):
		t.Fatal("subscriber goroutines did not exit after parent context cancellation")
	}
	assert.InDelta(t, 0.0, testutil.ToFloat64(src.metrics.activeSubscribers), 1e-9)
}

func TestLatestFrameMailboxConflatesToLatest(t *testing.T) {
	mb := newLatestFrameMailbox()
	assert.False(t, mb.push([][]byte{[]byte("frame1")}))
	assert.True(t, mb.push([][]byte{[]byte("frame2")}))
	assert.True(t, mb.push([][]byte{[]byte("frame3")}))

	frames, ok, err := mb.pop()
	require.True(t, ok)
	require.NoError(t, err)
	assert.Equal(t, "frame3", string(frames[0]))

	_, ok, err = mb.pop()
	assert.False(t, ok)
	assert.NoError(t, err)

	sentinel := errors.New("closed")
	mb.closeWithErr(sentinel)
	_, ok, err = mb.pop()
	assert.False(t, ok)
	assert.ErrorIs(t, err, sentinel)
}

func TestSourceIdleTimeoutReconnectsAndRecovers(t *testing.T) {
	port := reserveFreeTCPPort(t)
	pub := startTestPubSocket(t, port)

	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()

	src, err := NewSource(ctx, "idle-timeout-src", Config{
		SocketPort:   port,
		StalenessTTL: &metav1.Duration{Duration: 5 * time.Second},
	})
	require.NoError(t, err)
	src.cfg.idleTimeout = 80 * time.Millisecond
	src.cfg.reconnectMin = 15 * time.Millisecond
	src.cfg.reconnectMax = 50 * time.Millisecond

	ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
		ID:      k8stypes.NamespacedName{Namespace: "default", Name: "idle-ep"},
		Address: "127.0.0.1",
	}, fwkdl.NewMetrics())
	require.NoError(t, src.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}))
	schedEP := fwksched.NewEndpoint(ep.GetMetadata(), ep.GetMetrics(), ep.GetAttributes())

	// Receive initial frame seq=1.
	frame1 := buildLoadStatFrames(t, 1, []any{
		"LoadStat", int64(1), int64(2), int64(500), int64(1000), int64(0), int64(100),
	})
	require.Eventually(t, func() bool {
		_ = pub.Send(zmq4.NewMsgFrom(frame1...))
		snap, ok := attrloadsnapshot.Peek(schedEP, src.loadSnapshotDataKey)
		return ok && snap.Sequence == 1
	}, 5*time.Second, 15*time.Millisecond)

	// Go completely silent past idleTimeout (80ms) and assert an idle_timeout reconnect fires.
	beforeReconn := testutil.ToFloat64(src.metrics.reconnIdleTimeout)
	require.Eventually(t, func() bool {
		return testutil.ToFloat64(src.metrics.reconnIdleTimeout) > beforeReconn
	}, 2*time.Second, 20*time.Millisecond)

	// After reconnect, a newly published frame seq=2 must be received cleanly.
	frame2 := buildLoadStatFrames(t, 2, []any{
		"LoadStat", int64(3), int64(4), int64(700), int64(1000), int64(0), int64(512),
	})
	require.Eventually(t, func() bool {
		_ = pub.Send(zmq4.NewMsgFrom(frame2...))
		snap, ok := attrloadsnapshot.Peek(schedEP, src.loadSnapshotDataKey)
		return ok && snap.Sequence == 2
	}, 5*time.Second, 15*time.Millisecond)

	snap, ok := attrloadsnapshot.Peek(schedEP, src.loadSnapshotDataKey)
	require.True(t, ok)
	assert.Equal(t, int64(512), snap.WaitingUncachedTokens)

	cancel()
	src.wg.Wait()
}

func TestSourceLabelChangeUnmatchClearsAttributeImmediately(t *testing.T) {
	port := reserveFreeTCPPort(t)
	pub := startTestPubSocket(t, port)

	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()

	src, err := NewSource(ctx, "label-unmatch-src", Config{
		SocketPort:       port,
		PodLabelSelector: "llm-d.ai/engine-type=sglang",
		StalenessTTL:     &metav1.Duration{Duration: 30 * time.Second},
	})
	require.NoError(t, err)
	src.cfg.reconnectMin = 15 * time.Millisecond
	src.cfg.reconnectMax = 50 * time.Millisecond

	ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
		ID:      k8stypes.NamespacedName{Namespace: "default", Name: "relabel-ep"},
		Address: "127.0.0.1",
		Labels:  map[string]string{"llm-d.ai/engine-type": "sglang"},
	}, fwkdl.NewMetrics())
	require.NoError(t, src.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}))
	schedEP := fwksched.NewEndpoint(ep.GetMetadata(), ep.GetMetrics(), ep.GetAttributes())

	frame := buildLoadStatFrames(t, 1, []any{
		"LoadStat", int64(2), int64(3), int64(1000), int64(4000), int64(0), int64(256),
	})
	require.Eventually(t, func() bool {
		_ = pub.Send(zmq4.NewMsgFrom(frame...))
		snap, ok := attrloadsnapshot.Peek(schedEP, src.loadSnapshotDataKey)
		return ok && snap.Sequence == 1
	}, 5*time.Second, 15*time.Millisecond)

	// Relabel endpoint so it no longer matches podLabelSelector.
	ep.UpdateMetadata(&fwkdl.EndpointMetadata{
		ID:      k8stypes.NamespacedName{Namespace: "default", Name: "relabel-ep"},
		Address: "127.0.0.1",
		Labels:  map[string]string{"llm-d.ai/engine-type": "vllm"},
	})
	require.NoError(t, src.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}))

	// Snapshot must become absent immediately without waiting for StalenessTTL.
	_, ok := attrloadsnapshot.Peek(schedEP, src.loadSnapshotDataKey)
	assert.False(t, ok)
	src.mu.Lock()
	assert.Empty(t, src.subs)
	src.mu.Unlock()

	cancel()
	src.wg.Wait()
}

func TestSourceRecreatedEndpointUnmatchingSelectorStopsOldSubscriber(t *testing.T) {
	port := reserveFreeTCPPort(t)
	pub := startTestPubSocket(t, port)

	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()

	src, err := NewSource(ctx, "recreated-unmatch-src", Config{
		SocketPort:       port,
		PodLabelSelector: "llm-d.ai/engine-type=sglang",
		StalenessTTL:     &metav1.Duration{Duration: 30 * time.Second},
	})
	require.NoError(t, err)
	src.cfg.reconnectMin = 15 * time.Millisecond
	src.cfg.reconnectMax = 50 * time.Millisecond

	id := k8stypes.NamespacedName{Namespace: "default", Name: "recreated-ep"}
	ep1 := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
		ID:      id,
		Address: "127.0.0.1",
		Labels:  map[string]string{"llm-d.ai/engine-type": "sglang"},
	}, fwkdl.NewMetrics())
	require.NoError(t, src.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep1}))
	schedEP1 := fwksched.NewEndpoint(ep1.GetMetadata(), ep1.GetMetrics(), ep1.GetAttributes())

	frame := buildLoadStatFrames(t, 1, []any{
		"LoadStat", int64(1), int64(0), int64(500), int64(4000), int64(0),
	})
	require.Eventually(t, func() bool {
		_ = pub.Send(zmq4.NewMsgFrom(frame...))
		snap, ok := attrloadsnapshot.Peek(schedEP1, src.loadSnapshotDataKey)
		return ok && snap.Sequence == 1
	}, 5*time.Second, 15*time.Millisecond)

	// Datastore recreates the endpoint with a NEW pointer and non-matching labels
	// (e.g. pod recreated with a new IP/engine label before EventDelete(ep1)).
	ep2 := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
		ID:      id,
		Address: "127.0.0.2",
		Labels:  map[string]string{"llm-d.ai/engine-type": "vllm"},
	}, fwkdl.NewMetrics())
	require.NoError(t, src.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep2}))

	src.mu.Lock()
	assert.Empty(t, src.subs, "EventAddOrUpdate with non-matching recreated endpoint must stop old subscriber")
	src.mu.Unlock()
	_, ok := attrloadsnapshot.Peek(schedEP1, src.loadSnapshotDataKey)
	assert.False(t, ok)
	require.Eventually(t, func() bool {
		return testutil.ToFloat64(src.metrics.activeSubscribers) == 0
	}, 3*time.Second, 10*time.Millisecond, "old subscriber goroutine must exit promptly")

	cancel()
	src.wg.Wait()
}

func TestSourceOutOfRangeZMQPortLeavesNoZombieSubscriber(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()

	src, err := NewSource(ctx, "port-overflow-src", Config{SocketPort: 65535})
	require.NoError(t, err)

	beforeDialErr := testutil.ToFloat64(src.metrics.reconnDialErr)
	ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
		ID:        k8stypes.NamespacedName{Namespace: "default", Name: "overflow-ep"},
		Address:   "127.0.0.1",
		RankIndex: 1, // 65535 + 1 = 65536 > 65535
	}, fwkdl.NewMetrics())
	require.NoError(t, src.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}))

	src.mu.Lock()
	assert.Empty(t, src.subs)
	src.mu.Unlock()
	assert.InDelta(t, 0.0, testutil.ToFloat64(src.metrics.activeSubscribers), 1e-9)
	assert.InDelta(t, beforeDialErr+1.0, testutil.ToFloat64(src.metrics.reconnDialErr), 1e-9)

	cancel()
	src.wg.Wait()
}

func TestSourceDialFailsFastWithoutInnerRetries(t *testing.T) {
	port := reserveFreeTCPPort(t) // unbound port -> ECONNREFUSED
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()

	src, err := NewSource(ctx, "dial-fast-fail-src", Config{SocketPort: port})
	require.NoError(t, err)

	id := k8stypes.NamespacedName{Namespace: "default", Name: "refused-ep"}
	beforeDialErr := testutil.ToFloat64(src.metrics.reconnDialErr)
	start := time.Now()
	ok := src.subscribeOnce(ctx, id, fmt.Sprintf("tcp://127.0.0.1:%d", port), DefaultSGLangLoadTopic, &endpointSub{})
	elapsed := time.Since(start)

	assert.False(t, ok)
	assert.Less(t, elapsed, time.Second, "WithDialerMaxRetries(0) must avoid zmq4 default 10x250ms inner dial retries")
	assert.InDelta(t, beforeDialErr+1.0, testutil.ToFloat64(src.metrics.reconnDialErr), 1e-9)
}
