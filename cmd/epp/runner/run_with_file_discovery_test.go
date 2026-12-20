/*
Copyright 2025 The llm-d Authors.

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

package runner

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	pb "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"github.com/go-logr/logr/funcr"
	"github.com/spf13/pflag"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"
	healthPb "google.golang.org/grpc/health/grpc_health_v1"
	"k8s.io/apimachinery/pkg/types"

	fwknet "github.com/llm-d/llm-d-router/test/framework/net"
	testutils "github.com/llm-d/llm-d-router/test/utils"

	"github.com/llm-d/llm-d-router/pkg/epp/datastore"
	"github.com/llm-d/llm-d-router/pkg/epp/engine"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	localsyncer "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/cross_plugin/local"
	datasourcemocks "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/mocks"
	runserver "github.com/llm-d/llm-d-router/pkg/epp/server"
)

const (
	testPoolName          = "test-pool"
	recordingSyncerType   = "recording-cross-replica-syncer"
	recordingSyncerPlugin = "recording-syncer"
)

type recordingSyncer struct {
	fwkdl.CrossReplicaSyncer
	typedName fwkplugin.TypedName
	mu        sync.RWMutex
	sets      map[string]struct{}
}

func newRecordingSyncer(name string) *recordingSyncer {
	return &recordingSyncer{
		CrossReplicaSyncer: localsyncer.NewLocalSyncer(name, "test-replica"),
		typedName:          fwkplugin.TypedName{Type: recordingSyncerType, Name: name},
		sets:               make(map[string]struct{}),
	}
}

func (s *recordingSyncer) TypedName() fwkplugin.TypedName {
	return s.typedName
}

func (s *recordingSyncer) Set(ctx context.Context, spec fwkdl.CrossReplicaSpec, endpointID string) error {
	if err := s.CrossReplicaSyncer.Set(ctx, spec, endpointID); err != nil {
		return err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	s.sets[string(spec.StateKey)+":"+endpointID] = struct{}{}
	return nil
}

func (s *recordingSyncer) hasSet(key fwkdl.StateKey, endpointID string) bool {
	s.mu.RLock()
	defer s.mu.RUnlock()
	_, ok := s.sets[string(key)+":"+endpointID]
	return ok
}

// TestRunWithFileDiscovery_Smoke is a wiring test for the file-discovery path.
// It does not exercise ext_proc routing; that lives in the integration test.
// The assertions cover discovery plugin resolution, the RunnableGroup Ready
// gate, server listener binding, and cross-replica publication for discovered
// endpoints.
func TestRunWithFileDiscovery_Smoke(t *testing.T) {
	syncer := newRecordingSyncer(recordingSyncerPlugin)
	fwkplugin.Register(recordingSyncerType, fwkplugin.StabilityBeta, func(_ string, _ *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
		return syncer, nil
	})

	dir := t.TempDir()
	endpointsPath := filepath.Join(dir, "endpoints.yaml")
	require.NoError(t, os.WriteFile(endpointsPath, []byte(
		"endpoints:\n"+
			"  - name: stub\n"+
			"    namespace: test-ns\n"+
			"    address: 127.0.0.1\n"+
			"    port: \"19999\"\n"), 0o644))

	configText := fmt.Sprintf(`apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
featureGates:
  - flowControl
plugins:
  - name: file-discovery
    type: file-discovery
    parameters:
      path: %q
      watchFile: false
  - name: random-picker
    type: random-picker
  - name: single-profile-handler
    type: single-profile-handler
  - name: metrics-source
    type: metrics-data-source
  - name: metrics-extractor
    type: core-metrics-extractor
  - name: recording-syncer
    type: recording-cross-replica-syncer
  - name: inflight-load-producer
    type: inflight-load-producer
schedulingProfiles:
  - name: default
    plugins:
      - pluginRef: random-picker
flowControl:
  priorityBands:
    - priority: 0
  crossReplica:
    syncerPluginRef: recording-syncer
    syncInterval: 5ms
dataLayer:
  injectDefaults: false
  crossReplica:
    syncerPluginRef: recording-syncer
    syncInterval: 5ms
  discovery:
    endpoints:
      pluginRef: file-discovery
  sources:
    - pluginRef: metrics-source
      extractors:
        - pluginRef: metrics-extractor
`, endpointsPath)

	// Reserve live listeners so the runner binds directly with no gap between
	// port selection and use; metrics isn't dialed here so it can still use an
	// OS-assigned port.
	grpcListener, err := fwknet.ReserveListener()
	require.NoError(t, err)
	t.Cleanup(func() { _ = grpcListener.Close() })
	grpcPort := uint16(grpcListener.Addr().(*net.TCPAddr).Port) //#nosec -- port is an OS-assigned ephemeral TCP port, always <= 65535

	healthListener, err := fwknet.ReserveListener()
	require.NoError(t, err)
	t.Cleanup(func() { _ = healthListener.Close() })
	healthPort := uint16(healthListener.Addr().(*net.TCPAddr).Port) //#nosec -- port is an OS-assigned ephemeral TCP port, always <= 65535

	opts := runserver.NewOptions()
	opts.GRPCPort = grpcPort
	opts.GRPCHealthPort = healthPort
	opts.MetricsPort = 0
	opts.SecureServing = false
	opts.HealthChecking = true
	opts.EnablePprof = false
	opts.PoolName = testPoolName
	opts.PoolNamespace = "test-ns"
	opts.ConfigText = configText
	opts.GRPCMaxRecvMsgSize = 6 * 1024 * 1024
	opts.GRPCMaxSendMsgSize = 6 * 1024 * 1024

	r := NewRunner()
	r.grpcListener = grpcListener
	r.healthListener = healthListener
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	rawConfig, err := r.parseConfigurationPhaseOne(ctx, opts)
	require.NoError(t, err)
	require.NotNil(t, rawConfig.DataLayer)
	require.NotNil(t, rawConfig.DataLayer.Discovery)
	require.NotNil(t, rawConfig.DataLayer.Discovery.Endpoints)

	runErr := make(chan error, 1)
	go func() { runErr <- r.runWithFileDiscovery(ctx, opts, rawConfig) }()

	// Health gRPC is gated on the discovery plugin's Ready() channel. Reaching
	// SERVING proves: the plugin loaded ./endpoints.yaml, fired Ready, and the
	// runnable group started both the health server and (separately) the ext_proc
	// server. If phaseTwo and resolveDiscovery disagreed on the plugin instance,
	// Start() would never run and this would time out.
	healthAddr := fmt.Sprintf("127.0.0.1:%d", healthPort)
	deadline := time.After(10 * time.Second)
	for {
		select {
		case err := <-runErr:
			t.Fatalf("runWithFileDiscovery exited before health came up: %v", err)
		case <-deadline:
			t.Fatal("timeout waiting for health gRPC to reach SERVING")
		default:
		}
		if checkHealthServing(healthAddr) {
			break
		}
		time.Sleep(50 * time.Millisecond)
	}

	// ext_proc port is bound (also gated on Ready).
	extProcConn, err := net.DialTimeout("tcp", fmt.Sprintf("127.0.0.1:%d", grpcPort), time.Second)
	require.NoError(t, err, "ext_proc port should accept TCP connections")
	_ = extProcConn.Close()

	// Verify that the gRPC maximum message size limit is correctly set to 6MB.
	// We send a request body of 4.5MB which exceeds the default 4MB limit but is within 6MB.
	cc, err := grpc.NewClient(fmt.Sprintf("127.0.0.1:%d", grpcPort), grpc.WithTransportCredentials(insecure.NewCredentials()))
	require.NoError(t, err)
	defer cc.Close()

	client := pb.NewExternalProcessorClient(cc)
	process, err := client.Process(ctx)
	require.NoError(t, err)

	largeBodySize := 4500000 // 4.5MB
	largeBodyBytes := make([]byte, largeBodySize)
	for i := range largeBodyBytes {
		largeBodyBytes[i] = 'a'
	}
	largeBodyJSON, err := json.Marshal(map[string]any{
		"model":  "stub",
		"prompt": string(largeBodyBytes),
	})
	require.NoError(t, err)

	request := &pb.ProcessingRequest{
		Request: &pb.ProcessingRequest_RequestBody{
			RequestBody: &pb.HttpBody{
				Body:        largeBodyJSON,
				EndOfStream: true,
			},
		},
	}

	err = process.Send(request)
	if err == nil {
		_, err = process.Recv()
	}
	if err != nil {
		assert.NotContains(t, err.Error(), "ResourceExhausted")
		assert.NotContains(t, err.Error(), "message larger than max")
	}

	// Confirm the resolved discovery plugin matches the one the loader registered.
	disc, err := engine.ResolveEndpointDiscovery(r.PluginHandle, rawConfig)
	require.NoError(t, err)
	assert.Equal(t, "file-discovery", disc.TypedName().Type)
	assert.Equal(t, "file-discovery", disc.TypedName().Name)

	_, ok := r.PluginHandle.Plugin(recordingSyncerPlugin).(fwkdl.CrossReplicaSyncer)
	require.True(t, ok)
	require.Eventually(t, func() bool {
		return syncer.hasSet("inflight:inflight-load-producer", "test-ns/stub")
	}, 2*time.Second, 10*time.Millisecond, "file-discovery endpoint should publish cross-replica state")
	require.Eventually(t, func() bool {
		return syncer.hasSet("flowcontrol-priorityband-demand:test-ns/"+testPoolName, "0")
	}, 2*time.Second, 10*time.Millisecond, "file-discovery mode should publish flow-control band demand")

	cancel()
	select {
	case err := <-runErr:
		if err != nil && !errors.Is(err, context.Canceled) {
			t.Fatalf("runWithFileDiscovery returned unexpected error: %v", err)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("runWithFileDiscovery did not return after context cancel")
	}
}

// startOrderSyncer records whether a write reached it before Start, and keeps the peer set it is given.
type startOrderSyncer struct {
	fwkdl.CrossReplicaSyncer
	mu             sync.Mutex
	started        bool
	sets           int
	setBeforeStart bool
	source         fwkdl.PeerSource
}

func (s *startOrderSyncer) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "start-order-syncer", Name: "start-order-syncer"}
}

func (s *startOrderSyncer) Start(context.Context) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.started = true
	return nil
}

func (s *startOrderSyncer) SetPeerSource(source fwkdl.PeerSource) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.source = source
}

func (s *startOrderSyncer) Set(ctx context.Context, spec fwkdl.CrossReplicaSpec, endpointID string) error {
	s.recordSet()
	return s.CrossReplicaSyncer.Set(ctx, spec, endpointID)
}

func (s *startOrderSyncer) SetBatch(ctx context.Context, spec fwkdl.CrossReplicaSpec, endpointIDs []string, _ time.Duration) map[string]error {
	s.recordSet()
	failed := map[string]error{}
	for _, id := range endpointIDs {
		if err := s.CrossReplicaSyncer.Set(ctx, spec, id); err != nil {
			failed[id] = err
		}
	}
	return failed
}

func (s *startOrderSyncer) recordSet() {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.sets++
	if !s.started {
		s.setBeforeStart = true
	}
}

// peers returns the peer set once the publisher has written at least once.
func (s *startOrderSyncer) peers() []fwkdl.PeerMetadata {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.sets == 0 || s.source == nil {
		return nil
	}
	return s.source.Peers()
}

// pushingPeerDiscovery reports one peer as soon as it starts.
type pushingPeerDiscovery struct {
	peer  fwkdl.PeerMetadata
	ready chan struct{}
}

func (d *pushingPeerDiscovery) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "pushing-peer-discovery", Name: "pushing-peer-discovery"}
}

func (d *pushingPeerDiscovery) Start(ctx context.Context, notifier fwkdl.PeerNotifier) error {
	notifier.Upsert(&d.peer)
	close(d.ready)
	<-ctx.Done()
	return nil
}

func (d *pushingPeerDiscovery) Ready() <-chan struct{} { return d.ready }

// TestRunWithFileDiscovery_FlowControlSyncer covers a syncer set only under flowControl.crossReplica:
// it is started before the flow control publisher writes to it, and peer discovery runs and feeds it.
func TestRunWithFileDiscovery_FlowControlSyncer(t *testing.T) {
	syncer := &startOrderSyncer{CrossReplicaSyncer: localsyncer.NewLocalSyncer("start-order-syncer", "test-replica")}
	fwkplugin.Register("start-order-syncer", fwkplugin.StabilityBeta, func(_ string, _ *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
		return syncer, nil
	})
	peer := fwkdl.PeerMetadata{ID: types.NamespacedName{Namespace: "test-ns", Name: "epp-1"}, Address: "10.0.0.2", Port: "9002"}
	disc := &pushingPeerDiscovery{peer: peer, ready: make(chan struct{})}
	fwkplugin.Register("pushing-peer-discovery", fwkplugin.StabilityBeta, func(_ string, _ *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
		return disc, nil
	})

	endpointsPath := filepath.Join(t.TempDir(), "endpoints.yaml")
	require.NoError(t, os.WriteFile(endpointsPath, []byte("endpoints: []\n"), 0o644))

	grpcListener, err := fwknet.ReserveListener()
	require.NoError(t, err)
	t.Cleanup(func() { _ = grpcListener.Close() })
	healthListener, err := fwknet.ReserveListener()
	require.NoError(t, err)
	t.Cleanup(func() { _ = healthListener.Close() })

	opts := runserver.NewOptions()
	opts.MetricsPort = 0
	opts.SecureServing = false
	opts.PoolName = testPoolName
	opts.PoolNamespace = "test-ns"
	opts.ConfigText = fmt.Sprintf(`apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
featureGates:
- flowControl
plugins:
- name: file-discovery
  type: file-discovery
  parameters:
    path: %q
    watchFile: false
- type: start-order-syncer
- type: pushing-peer-discovery
flowControl:
  crossReplica:
    syncerPluginRef: start-order-syncer
    syncInterval: 5ms
  priorityBands:
  - priority: 0
dataLayer:
  discovery:
    endpoints:
      pluginRef: file-discovery
    peers:
      pluginRef: pushing-peer-discovery
`, endpointsPath)

	r := NewRunner()
	r.grpcListener = grpcListener
	r.healthListener = healthListener
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	rawConfig, err := r.parseConfigurationPhaseOne(ctx, opts)
	require.NoError(t, err)

	runErr := make(chan error, 1)
	go func() { runErr <- r.runWithFileDiscovery(ctx, opts, rawConfig) }()

	deadline := time.After(10 * time.Second)
	for len(syncer.peers()) == 0 {
		select {
		case err := <-runErr:
			t.Fatalf("runWithFileDiscovery exited before the syncer was written to: %v", err)
		case <-deadline:
			t.Fatal("timeout waiting for a flow control write and a discovered peer")
		case <-time.After(10 * time.Millisecond):
		}
	}
	assert.Equal(t, []fwkdl.PeerMetadata{peer}, syncer.peers(), "the syncer sees the peer that discovery reported")
	syncer.mu.Lock()
	assert.False(t, syncer.setBeforeStart, "the flow control publisher wrote before the syncer was started")
	syncer.mu.Unlock()

	cancel()
	select {
	case err := <-runErr:
		if err != nil && !errors.Is(err, context.Canceled) {
			t.Fatalf("runWithFileDiscovery returned unexpected error: %v", err)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("runWithFileDiscovery did not return after context cancel")
	}
}

// TestRunWithFileDiscovery_ListenerTakesPrecedenceOverPort is a regression test
// for the port bind race in
// https://github.com/llm-d/llm-d-router/issues/2858: picking a free port,
// closing the listener, and later binding that bare port number leaves a
// window in which another process can take it, producing "address already in
// use". Reserving a live listener and handing it to the server removes the
// window because the port is never released between selection and use.
//
// This test proves the runner actually takes that path: opts.GRPCPort and
// opts.GRPCHealthPort are set to a port a decoy listener already holds, so
// binding by number would fail immediately. runWithFileDiscovery must ignore
// those numbers and serve on r.grpcListener / r.healthListener instead.
func TestRunWithFileDiscovery_ListenerTakesPrecedenceOverPort(t *testing.T) {
	dir := t.TempDir()
	endpointsPath := filepath.Join(dir, "endpoints.yaml")
	require.NoError(t, os.WriteFile(endpointsPath, []byte("endpoints: []\n"), 0o644))

	configText := fmt.Sprintf(`apiVersion: llm-d.ai/v1alpha1
kind: EndpointPickerConfig
plugins:
  - name: file-discovery
    type: file-discovery
    parameters:
      path: %q
      watchFile: false
  - name: random-picker
    type: random-picker
  - name: single-profile-handler
    type: single-profile-handler
  - name: metrics-source
    type: metrics-data-source
  - name: metrics-extractor
    type: core-metrics-extractor
schedulingProfiles:
  - name: default
    plugins:
      - pluginRef: random-picker
dataLayer:
  injectDefaults: false
  discovery:
    pluginRef: file-discovery
  sources:
    - pluginRef: metrics-source
      extractors:
        - pluginRef: metrics-extractor
`, endpointsPath)

	grpcListener, err := fwknet.ReserveListener()
	require.NoError(t, err)
	defer grpcListener.Close()
	healthListener, err := fwknet.ReserveListener()
	require.NoError(t, err)
	defer healthListener.Close()

	// decoyListener occupies a port that opts.GRPCPort/opts.GRPCHealthPort will
	// name. If runWithFileDiscovery bound by number instead of using the
	// injected listeners, net.Listen on that port would fail here. Bind the
	// wildcard address, the same one runnable.GRPCServer binds, so the
	// collision is guaranteed on macOS as well as Linux: fwknet.ReserveListener
	// binds only 127.0.0.1, which does not shadow [::]:<port> on macOS.
	decoyListener, err := net.Listen("tcp", ":0") //#nosec -- 0.0.0.0 needed for multi-NIC test
	require.NoError(t, err)
	defer decoyListener.Close()
	decoyPort := uint16(decoyListener.Addr().(*net.TCPAddr).Port) //#nosec -- port is an OS-assigned ephemeral TCP port, always <= 65535

	opts := runserver.NewOptions()
	opts.GRPCPort = decoyPort
	opts.GRPCHealthPort = decoyPort
	opts.MetricsPort = 0
	opts.SecureServing = false
	opts.HealthChecking = true
	opts.PoolName = testPoolName
	opts.PoolNamespace = "test-ns"
	opts.ConfigText = configText

	r := NewRunner()
	r.grpcListener = grpcListener
	r.healthListener = healthListener
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	rawConfig, err := r.parseConfigurationPhaseOne(ctx, opts)
	require.NoError(t, err)

	runErr := make(chan error, 1)
	go func() { runErr <- r.runWithFileDiscovery(ctx, opts, rawConfig) }()

	healthAddr := healthListener.Addr().String()
	deadline := time.After(10 * time.Second)
	for {
		select {
		case err := <-runErr:
			t.Fatalf("runWithFileDiscovery exited before health came up: %v", err)
		case <-deadline:
			t.Fatal("timeout waiting for health gRPC to reach SERVING")
		default:
		}
		if checkHealthServing(healthAddr) {
			break
		}
		time.Sleep(50 * time.Millisecond)
	}

	cc, err := grpc.NewClient(grpcListener.Addr().String(), grpc.WithTransportCredentials(insecure.NewCredentials()))
	require.NoError(t, err)
	defer cc.Close()
	processCtx, processCancel := context.WithTimeout(ctx, time.Second)
	defer processCancel()
	process, err := pb.NewExternalProcessorClient(cc).Process(processCtx)
	require.NoError(t, err)
	err = process.Send(&pb.ProcessingRequest{
		Request: &pb.ProcessingRequest_RequestBody{
			RequestBody: &pb.HttpBody{EndOfStream: true},
		},
	})
	if err == nil {
		_, err = process.Recv()
	}
	require.NoError(t, err, "ext_proc should be serving on the injected listener, not the decoy port")

	cancel()
	select {
	case err := <-runErr:
		if err != nil && !errors.Is(err, context.Canceled) {
			t.Fatalf("runWithFileDiscovery returned unexpected error: %v", err)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("runWithFileDiscovery did not return after context cancel")
	}
}

// TestRunWithFileDiscovery_LogsDataLayerError is a regression test for
// https://github.com/llm-d/llm-d-router/issues/4395: a data layer that fails
// to configure made the EPP exit with status 1 and no log line naming the
// error, because the file-discovery path returned the error without logging it.
func TestRunWithFileDiscovery_LogsDataLayerError(t *testing.T) {
	dir := t.TempDir()
	endpointsPath := filepath.Join(dir, "endpoints.yaml")
	require.NoError(t, os.WriteFile(endpointsPath, []byte("endpoints: []\n"), 0o644))

	// injectDefaults: false with no sources makes dlRuntime.Configure fail
	// with "data layer enabled but no data sources configured".
	configText := fmt.Sprintf(`apiVersion: llm-d.ai/v1alpha1
kind: EndpointPickerConfig
plugins:
  - name: file-discovery
    type: file-discovery
    parameters:
      path: %q
      watchFile: false
  - name: random-picker
    type: random-picker
  - name: single-profile-handler
    type: single-profile-handler
schedulingProfiles:
  - name: default
    plugins:
      - pluginRef: random-picker
dataLayer:
  injectDefaults: false
  discovery:
    endpoints:
      pluginRef: file-discovery
`, endpointsPath)

	var mu sync.Mutex
	var logged strings.Builder
	previous := setupLog
	setupLog = funcr.New(func(prefix, args string) {
		mu.Lock()
		defer mu.Unlock()
		logged.WriteString(prefix + " " + args + "\n")
	}, funcr.Options{})
	t.Cleanup(func() { setupLog = previous })

	opts := runserver.NewOptions()
	opts.MetricsPort = 0
	opts.SecureServing = false
	opts.PoolName = testPoolName
	opts.PoolNamespace = "test-ns"
	opts.ConfigText = configText

	r := NewRunner()
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	rawConfig, err := r.parseConfigurationPhaseOne(ctx, opts)
	require.NoError(t, err)

	err = r.runFileDiscovery(ctx, opts, rawConfig)
	require.ErrorContains(t, err, "data layer enabled but no data sources configured")

	mu.Lock()
	defer mu.Unlock()
	assert.Contains(t, logged.String(), "File discovery mode failed")
	assert.Contains(t, logged.String(), "data layer enabled but no data sources configured")
}

// TestRunWithFileDiscovery_LogsRunnableError is a regression test for
// https://github.com/llm-d/llm-d-router/issues/4045: a server that failed to
// start made the EPP exit with status 1 and no log line naming the error,
// because the run group's error was returned without being logged.
func TestRunWithFileDiscovery_LogsRunnableError(t *testing.T) {
	dir := t.TempDir()
	endpointsPath := filepath.Join(dir, "endpoints.yaml")
	require.NoError(t, os.WriteFile(endpointsPath, []byte("endpoints: []\n"), 0o644))

	configText := fmt.Sprintf(`apiVersion: llm-d.ai/v1alpha1
kind: EndpointPickerConfig
plugins:
  - name: file-discovery
    type: file-discovery
    parameters:
      path: %q
      watchFile: false
  - name: random-picker
    type: random-picker
  - name: single-profile-handler
    type: single-profile-handler
  - name: metrics-source
    type: metrics-data-source
  - name: metrics-extractor
    type: core-metrics-extractor
schedulingProfiles:
  - name: default
    plugins:
      - pluginRef: random-picker
dataLayer:
  injectDefaults: false
  discovery:
    pluginRef: file-discovery
  sources:
    - pluginRef: metrics-source
      extractors:
        - pluginRef: metrics-extractor
`, endpointsPath)

	grpcListener, err := fwknet.ReserveListener()
	require.NoError(t, err)
	defer grpcListener.Close()
	healthListener, err := fwknet.ReserveListener()
	require.NoError(t, err)
	defer healthListener.Close()

	// With no --metrics-bind-address the metrics server binds its port on the
	// wildcard address, so a listener already holding that address makes it
	// fail to start.
	heldListener, err := net.Listen("tcp", ":0") //#nosec -- wildcard address, the one serveMetrics binds
	require.NoError(t, err)
	defer heldListener.Close()
	heldPort := uint16(heldListener.Addr().(*net.TCPAddr).Port) //#nosec -- port is an OS-assigned ephemeral TCP port, always <= 65535

	var mu sync.Mutex
	var logged strings.Builder
	previous := setupLog
	setupLog = funcr.New(func(prefix, args string) {
		mu.Lock()
		defer mu.Unlock()
		logged.WriteString(prefix + " " + args + "\n")
	}, funcr.Options{})
	t.Cleanup(func() { setupLog = previous })

	opts := runserver.NewOptions()
	opts.GRPCPort = uint16(grpcListener.Addr().(*net.TCPAddr).Port)         //#nosec -- port is an OS-assigned ephemeral TCP port, always <= 65535
	opts.GRPCHealthPort = uint16(healthListener.Addr().(*net.TCPAddr).Port) //#nosec -- port is an OS-assigned ephemeral TCP port, always <= 65535
	opts.MetricsPort = heldPort
	opts.SecureServing = false
	opts.HealthChecking = true
	opts.PoolName = testPoolName
	opts.PoolNamespace = "test-ns"
	opts.ConfigText = configText

	r := NewRunner()
	r.grpcListener = grpcListener
	r.healthListener = healthListener
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	rawConfig, err := r.parseConfigurationPhaseOne(ctx, opts)
	require.NoError(t, err)

	runErr := make(chan error, 1)
	go func() { runErr <- r.runFileDiscovery(ctx, opts, rawConfig) }()

	select {
	case err := <-runErr:
		require.ErrorContains(t, err, "metrics server")
	case <-time.After(10 * time.Second):
		t.Fatal("runFileDiscovery did not return after the metrics server failed to bind")
	}

	mu.Lock()
	defer mu.Unlock()
	assert.Contains(t, logged.String(), "File discovery mode failed")
	assert.Contains(t, logged.String(), "address already in use")
}

func checkHealthServing(addr string) bool {
	cc, err := grpc.NewClient(addr, grpc.WithTransportCredentials(insecure.NewCredentials()))
	if err != nil {
		return false
	}
	defer cc.Close()
	ctx, cancel := context.WithTimeout(context.Background(), 200*time.Millisecond)
	defer cancel()
	resp, err := healthPb.NewHealthClient(cc).Check(ctx, &healthPb.HealthCheckRequest{})
	return err == nil && resp.GetStatus() == healthPb.HealthCheckResponse_SERVING
}

type dummyAlphaPlugin struct {
	name       string
	pluginType string
}

func (p *dummyAlphaPlugin) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: p.pluginType, Name: p.name}
}

func TestServeMetrics_ServesPluginState(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	handle := testutils.NewTestHandle(ctx)
	handle.AddPlugin("dummy", &dummyAlphaPlugin{name: "dummy", pluginType: "dummy-type"})

	port, err := fwknet.GetFreePort()
	require.NoError(t, err)
	errCh := make(chan error, 1)
	go func() { errCh <- serveMetrics(ctx, fmt.Sprintf(":%d", port), false, handle, nil) }()

	url := fmt.Sprintf("http://127.0.0.1:%d%s", port, engine.PluginStateDebugPath)
	client := &http.Client{Timeout: 2 * time.Second}
	var body []byte
	require.Eventually(t, func() bool {
		resp, err := client.Get(url)
		if err != nil {
			return false
		}
		defer resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			return false
		}
		body, err = io.ReadAll(resp.Body)
		return err == nil
	}, 2*time.Second, 20*time.Millisecond, "plugin state endpoint should return 200")

	var state struct {
		Plugins map[string]json.RawMessage `json:"plugins"`
	}
	require.NoError(t, json.Unmarshal(body, &state))
	assert.Contains(t, state.Plugins, "dummy")

	cancel()
	require.NoError(t, <-errCh)
}

// TestServeMetrics_EndpointsAPIOptIn checks the endpoints API is only served
// on the metrics server when a handler is passed (--enable-endpoints-api).
func TestServeMetrics_EndpointsAPIOptIn(t *testing.T) {
	tests := []struct {
		name       string
		enabled    bool
		wantStatus int
	}{
		{name: "disabled by default", enabled: false, wantStatus: http.StatusNotFound},
		{name: "enabled", enabled: true, wantStatus: http.StatusOK},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()

			var endpointsAPI http.Handler
			if tc.enabled {
				endpointsAPI = engine.NewEndpointsAPIHandler(datastore.NewDatastore(ctx, nil), func() bool { return true })
			}
			port, err := fwknet.GetFreePort()
			require.NoError(t, err)
			errCh := make(chan error, 1)
			go func() {
				errCh <- serveMetrics(ctx, fmt.Sprintf(":%d", port), false, testutils.NewTestHandle(ctx), endpointsAPI)
			}()

			url := fmt.Sprintf("http://127.0.0.1:%d%s", port, engine.EndpointsAPIPath)
			client := &http.Client{Timeout: 2 * time.Second}
			var status int
			require.Eventually(t, func() bool {
				resp, err := client.Get(url)
				if err != nil {
					return false
				}
				defer resp.Body.Close()
				status = resp.StatusCode
				return true
			}, 2*time.Second, 20*time.Millisecond, "metrics server should accept connections")
			assert.Equal(t, tc.wantStatus, status)

			cancel()
			require.NoError(t, <-errCh)
		})
	}
}

// TestRunWithFileDiscovery_InvalidObjectivesFile checks that --objectives-file is
// read on the file-discovery path and that a bad file stops startup instead of
// letting every request run at priority 0.
func TestRunWithFileDiscovery_InvalidObjectivesFile(t *testing.T) {
	dir := t.TempDir()
	endpointsPath := filepath.Join(dir, "endpoints.yaml")
	require.NoError(t, os.WriteFile(endpointsPath, []byte("endpoints: []\n"), 0o644))
	objectivesPath := filepath.Join(dir, "objectives.yaml")
	require.NoError(t, os.WriteFile(objectivesPath, []byte("objectives:\n  - priority: 10\n"), 0o644))

	opts := runserver.NewOptions()
	opts.ObjectivesFile = objectivesPath
	opts.ConfigText = fmt.Sprintf(`apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
featureGates:
- flowControl
plugins:
  - name: file-discovery
    type: file-discovery
    parameters:
      path: %q
      watchFile: false
dataLayer:
  injectDefaults: false
  discovery:
    endpoints:
      pluginRef: file-discovery
`, endpointsPath)

	r := NewRunner()
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	rawConfig, err := r.parseConfigurationPhaseOne(ctx, opts)
	require.NoError(t, err)

	err = r.runWithFileDiscovery(ctx, opts, rawConfig)
	require.ErrorContains(t, err, "objective 0: name is required")
}

// TestRunWithFileDiscovery_RejectsSchedulingDecisionsHistory checks that
// --scheduling-decisions-history stops startup on the file-discovery path
// instead of being accepted with no endpoint served.
func TestRunWithFileDiscovery_RejectsSchedulingDecisionsHistory(t *testing.T) {
	dir := t.TempDir()
	endpointsPath := filepath.Join(dir, "endpoints.yaml")
	require.NoError(t, os.WriteFile(endpointsPath, []byte("endpoints: []\n"), 0o644))

	opts := runserver.NewOptions()
	opts.SchedulingDecisionsHistory = 10
	opts.ConfigText = fmt.Sprintf(`apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
  - name: file-discovery
    type: file-discovery
    parameters:
      path: %q
      watchFile: false
dataLayer:
  injectDefaults: false
  discovery:
    endpoints:
      pluginRef: file-discovery
`, endpointsPath)

	r := NewRunner()
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	rawConfig, err := r.parseConfigurationPhaseOne(ctx, opts)
	require.NoError(t, err)

	err = r.runWithFileDiscovery(ctx, opts, rawConfig)
	require.ErrorContains(t, err, `flag "scheduling-decisions-history" is not supported in file-discovery mode`)
}

func TestRunWithFileDiscovery_AlphaPluginBlockedByDefault(t *testing.T) {
	const alphaType = "alpha-test-plugin"
	var pluginHandle fwkplugin.Handle
	fwkplugin.Register(alphaType, fwkplugin.StabilityAlpha, func(name string, _ *json.Decoder, h fwkplugin.Handle) (fwkplugin.Plugin, error) {
		pluginHandle = h
		return &dummyAlphaPlugin{name: name, pluginType: alphaType}, nil
	})

	dir := t.TempDir()
	endpointsPath := filepath.Join(dir, "endpoints.yaml")
	require.NoError(t, os.WriteFile(endpointsPath, []byte("endpoints: []\n"), 0o644))

	configText := fmt.Sprintf(`apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
featureGates:
- flowControl
plugins:
  - name: file-discovery
    type: file-discovery
    parameters:
      path: %q
      watchFile: false
  - name: alpha-instance
    type: %s
dataLayer:
  injectDefaults: false
  discovery:
    endpoints:
      pluginRef: file-discovery
`, endpointsPath, alphaType)

	opts := runserver.NewOptions()
	opts.AllowExperimentalPlugins = false
	opts.ConfigText = configText

	r := NewRunner()
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	rawConfig, err := r.parseConfigurationPhaseOne(ctx, opts)
	require.NoError(t, err)

	err = r.runWithFileDiscovery(ctx, opts, rawConfig)
	require.Error(t, err)
	require.Contains(t, err.Error(), "has Alpha stability level, but command line flag --allow-experimental-plugins is not set")
	require.NotNil(t, r.servingCtx)
	require.ErrorIs(t, r.servingCtx.Err(), context.Canceled, "serving dependencies must stop on startup failure")
	require.NotNil(t, pluginHandle)
	require.Same(t, r.servingCtx, pluginHandle.Context())
	require.ErrorIs(t, pluginHandle.Context().Err(), context.Canceled, "plugin dependencies must stop on startup failure")
	require.Nil(t, r.PluginHandle)
}

func TestRunWithFileDiscovery_AlphaPluginAllowedWithFlag(t *testing.T) {
	const alphaType = "alpha-test-plugin-allowed"
	fwkplugin.Register(alphaType, fwkplugin.StabilityAlpha, func(name string, _ *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
		return &dummyAlphaPlugin{name: name, pluginType: alphaType}, nil
	})

	dir := t.TempDir()
	endpointsPath := filepath.Join(dir, "endpoints.yaml")
	require.NoError(t, os.WriteFile(endpointsPath, []byte("endpoints: []\n"), 0o644))

	configText := fmt.Sprintf(`apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
  - name: file-discovery
    type: file-discovery
    parameters:
      path: %q
      watchFile: false
  - name: alpha-instance
    type: %s
  - name: metrics-source
    type: metrics-data-source
  - name: metrics-extractor
    type: core-metrics-extractor
dataLayer:
  injectDefaults: false
  discovery:
    endpoints:
      pluginRef: file-discovery
  sources:
    - pluginRef: metrics-source
      extractors:
        - pluginRef: metrics-extractor
`, endpointsPath, alphaType)

	opts := runserver.NewOptions()
	opts.AllowExperimentalPlugins = true
	opts.ConfigText = configText

	r := NewRunner()
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	rawConfig, err := r.parseConfigurationPhaseOne(ctx, opts)
	require.NoError(t, err)

	// With AllowExperimentalPlugins = true, runWithFileDiscovery should pass the stability check.
	// We run it asynchronously and verify that it does NOT fail immediately with a stability error.
	runErr := make(chan error, 1)
	go func() { runErr <- r.runWithFileDiscovery(ctx, opts, rawConfig) }()

	select {
	case err := <-runErr:
		require.NoError(t, err, "runWithFileDiscovery should not fail on stability check when flag is enabled")
	case <-time.After(300 * time.Millisecond):
		// Clean shutdown
		cancel()
	}
}

// TestRun_FileDiscoveryConfigRunsWithoutKubernetes drives Run, not
// runWithFileDiscovery, with a file-discovery configuration and no
// --validate-config: Run must take the file-discovery path and serve, and a
// canceled context must end it cleanly. Reading a Kubernetes rest config fails
// in this test, so a Run that took the Kubernetes path returns that error.
func TestRun_FileDiscoveryConfigRunsWithoutKubernetes(t *testing.T) {
	// Any attempt to read a Kubernetes rest config fails: no kubeconfig is
	// readable and the process is not in a cluster.
	t.Setenv("KUBECONFIG", filepath.Join(t.TempDir(), "missing-kubeconfig"))
	t.Setenv("HOME", t.TempDir())
	t.Setenv("KUBERNETES_SERVICE_HOST", "")
	t.Setenv("KUBERNETES_SERVICE_PORT", "")

	endpointsPath := filepath.Join(t.TempDir(), "endpoints.yaml")
	require.NoError(t, os.WriteFile(endpointsPath, []byte(
		"endpoints:\n  - name: stub\n    address: 127.0.0.1\n    port: \"19999\"\n"), 0o644))
	configText := fmt.Sprintf(`apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
  - name: file-discovery
    type: file-discovery
    parameters:
      path: %q
      watchFile: false
  - name: random-picker
    type: random-picker
  - name: single-profile-handler
    type: single-profile-handler
  - name: metrics-source
    type: metrics-data-source
  - name: metrics-extractor
    type: core-metrics-extractor
schedulingProfiles:
  - name: default
    plugins:
      - pluginRef: random-picker
dataLayer:
  injectDefaults: false
  discovery:
    endpoints:
      pluginRef: file-discovery
  sources:
    - pluginRef: metrics-source
      extractors:
        - pluginRef: metrics-extractor
`, endpointsPath)

	grpcPort, err := fwknet.GetFreePort()
	require.NoError(t, err)
	healthPort, err := fwknet.GetFreePort()
	require.NoError(t, err)

	// Run parses os.Args into the global pflag.CommandLine.
	origArgs, origFlags := os.Args, pflag.CommandLine
	t.Cleanup(func() { os.Args, pflag.CommandLine = origArgs, origFlags })
	os.Args = []string{"epp", "--tracing=false", "--secure-serving=false", "--metrics-port=0",
		fmt.Sprintf("--grpc-port=%d", grpcPort), fmt.Sprintf("--grpc-health-port=%d", healthPort),
		"--config-text=" + configText}
	pflag.CommandLine = pflag.NewFlagSet("epp", pflag.ContinueOnError)

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	done := make(chan error, 1)
	go func() { done <- NewRunner().Run(ctx) }()

	healthAddr := fmt.Sprintf("127.0.0.1:%d", healthPort)
	var earlyErr error
	returnedEarly := false
	require.Eventually(t, func() bool {
		select {
		case earlyErr = <-done:
			returnedEarly = true
			return true
		default:
		}
		return checkHealthServing(healthAddr)
	}, 30*time.Second, 50*time.Millisecond, "file-discovery health server never reported SERVING")
	require.False(t, returnedEarly, "Run returned before serving: %v", earlyErr)

	cancel()
	select {
	case err := <-done:
		if err != nil {
			require.ErrorIs(t, err, context.Canceled)
		}
	case <-time.After(30 * time.Second):
		t.Fatal("Run did not return after the context was canceled")
	}
}

// startableSource records that the runner called its Start.
type startableSource struct {
	*datasourcemocks.MetricsDataSource
	started  chan struct{}
	once     sync.Once
	startCtx context.Context
	startErr error
}

func (s *startableSource) Start(ctx context.Context) error {
	s.once.Do(func() {
		s.startCtx = ctx
		close(s.started)
	})
	return s.startErr
}

// File-discovery mode must start polling sources (e.g. HTTP cert reload) like Kubernetes mode does.
func TestRunWithFileDiscovery_StartsPollingSources(t *testing.T) {
	t.Run("serves after start", func(t *testing.T) { testStartsPollingSources(t, nil) })
	t.Run("start error stops startup", func(t *testing.T) {
		testStartsPollingSources(t, errors.New("certificate watcher failed"))
	})
}

func testStartsPollingSources(t *testing.T, startErr error) {
	const srcType = "startable-polling-source"
	src := &startableSource{
		MetricsDataSource: datasourcemocks.NewDataSource(fwkplugin.TypedName{Type: srcType, Name: "src"}),
		started:           make(chan struct{}),
		startErr:          startErr,
	}
	fwkplugin.Register(srcType, fwkplugin.StabilityBeta, func(string, *json.Decoder, fwkplugin.Handle) (fwkplugin.Plugin, error) {
		return src, nil
	})
	t.Cleanup(func() {
		delete(fwkplugin.Registry, srcType)
		delete(fwkplugin.RegistryMetadata, srcType)
	})

	endpointsPath := filepath.Join(t.TempDir(), "endpoints.yaml")
	require.NoError(t, os.WriteFile(endpointsPath, []byte("endpoints: []\n"), 0o644))
	opts := runserver.NewOptions()
	opts.MetricsPort = 0
	opts.ConfigText = fmt.Sprintf(`apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
  - {name: file-discovery, type: file-discovery, parameters: {path: %q, watchFile: false}}
  - {name: src, type: %s}
  - {name: extractor, type: core-metrics-extractor}
dataLayer:
  injectDefaults: false
  discovery: {endpoints: {pluginRef: file-discovery}}
  sources: [{pluginRef: src, extractors: [{pluginRef: extractor}]}]
`, endpointsPath, srcType)

	r := NewRunner()
	var err error
	r.grpcListener, err = fwknet.ReserveListener()
	require.NoError(t, err)
	defer r.grpcListener.Close()
	r.healthListener, err = fwknet.ReserveListener()
	require.NoError(t, err)
	defer r.healthListener.Close()
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	rawConfig, err := r.parseConfigurationPhaseOne(ctx, opts)
	require.NoError(t, err)
	runErr := make(chan error, 1)
	go func() { runErr <- r.runWithFileDiscovery(ctx, opts, rawConfig) }()

	if startErr != nil {
		// A source that cannot start stops startup instead of serving without its background work.
		// The runner returns as soon as Start fails, so started is checked only after that.
		select {
		case err := <-runErr:
			require.ErrorIs(t, err, startErr)
		case <-time.After(10 * time.Second):
			t.Fatal("runWithFileDiscovery did not return")
		}
		select {
		case <-src.started:
		default:
			t.Fatal("runWithFileDiscovery returned without starting the polling source")
		}
	} else {
		select {
		case <-src.started:
		case err := <-runErr:
			t.Fatalf("runWithFileDiscovery exited before starting the polling source: %v", err)
		case <-time.After(10 * time.Second):
			t.Fatal("polling source was not started")
		}
		cancel()
		select {
		case err := <-runErr:
			if err != nil && !errors.Is(err, context.Canceled) {
				t.Fatalf("runWithFileDiscovery returned unexpected error: %v", err)
			}
		case <-time.After(10 * time.Second):
			t.Fatal("runWithFileDiscovery did not return")
		}
	}
	// The source runs on the serving context, which ends when the runner returns.
	require.Same(t, r.servingCtx, src.startCtx)
	require.ErrorIs(t, r.servingCtx.Err(), context.Canceled)
}

type blockingDiscovery struct {
	*readyDiscovery
}

func (d *blockingDiscovery) Start(ctx context.Context, _ fwkdl.DiscoveryNotifier) error {
	<-ctx.Done()
	return nil
}

func startFileDiscoveryForEndpointsAPI(t *testing.T, enableEndpointsAPI bool) (string, *blockingDiscovery, func()) {
	t.Helper()
	const discType = "endpoints-api-blocking-discovery"
	disc := &blockingDiscovery{readyDiscovery: &readyDiscovery{ready: make(chan struct{})}}
	fwkplugin.Register(discType, fwkplugin.StabilityBeta, func(string, *json.Decoder, fwkplugin.Handle) (fwkplugin.Plugin, error) {
		return disc, nil
	})
	t.Cleanup(func() {
		delete(fwkplugin.Registry, discType)
		delete(fwkplugin.RegistryMetadata, discType)
	})

	metricsPort, err := fwknet.GetFreePort()
	require.NoError(t, err)
	opts := runserver.NewOptions()
	opts.MetricsBindAddress = "127.0.0.1"
	opts.MetricsPort = uint16(metricsPort) //#nosec -- port is an OS-assigned ephemeral TCP port, always <= 65535
	opts.EnableEndpointsAPI = enableEndpointsAPI
	opts.ConfigText = fmt.Sprintf(`apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
  - {name: disc, type: %s}
  - {name: src, type: metrics-data-source}
  - {name: extractor, type: core-metrics-extractor}
dataLayer:
  injectDefaults: false
  discovery: {endpoints: {pluginRef: disc}}
  sources: [{pluginRef: src, extractors: [{pluginRef: extractor}]}]
`, discType)

	r := NewRunner()
	r.grpcListener, err = fwknet.ReserveListener()
	require.NoError(t, err)
	t.Cleanup(func() { _ = r.grpcListener.Close() })
	r.healthListener, err = fwknet.ReserveListener()
	require.NoError(t, err)
	t.Cleanup(func() { _ = r.healthListener.Close() })

	ctx, cancel := context.WithCancel(t.Context())
	rawConfig, err := r.parseConfigurationPhaseOne(ctx, opts)
	require.NoError(t, err)
	runErr := make(chan error, 1)
	go func() { runErr <- r.runWithFileDiscovery(ctx, opts, rawConfig) }()

	var stopOnce sync.Once
	stop := func() {
		stopOnce.Do(func() {
			cancel()
			select {
			case err := <-runErr:
				if err != nil && !errors.Is(err, context.Canceled) {
					t.Errorf("runWithFileDiscovery returned unexpected error: %v", err)
				}
			case <-time.After(10 * time.Second):
				t.Error("runWithFileDiscovery did not return")
			}
		})
	}
	t.Cleanup(stop)
	return fmt.Sprintf("http://127.0.0.1:%d%s", metricsPort, engine.EndpointsAPIPath), disc, stop
}

func TestRunWithFileDiscovery_EndpointsAPI(t *testing.T) {
	client := &http.Client{Timeout: 2 * time.Second}
	waitStatus := func(t *testing.T, url string) int {
		t.Helper()
		var status int
		require.Eventually(t, func() bool {
			resp, err := client.Get(url)
			if err != nil {
				return false
			}
			_ = resp.Body.Close()
			status = resp.StatusCode
			return true
		}, 5*time.Second, 10*time.Millisecond, "metrics server did not accept connections")
		return status
	}

	t.Run("disabled", func(t *testing.T) {
		url, _, stop := startFileDiscoveryForEndpointsAPI(t, false)
		require.Equal(t, http.StatusNotFound, waitStatus(t, url))
		stop()
	})

	t.Run("enabled", func(t *testing.T) {
		url, disc, stop := startFileDiscoveryForEndpointsAPI(t, true)
		require.Equal(t, http.StatusServiceUnavailable, waitStatus(t, url))
		close(disc.ready)
		require.Equal(t, http.StatusOK, waitStatus(t, url))
		stop()
	})
}
