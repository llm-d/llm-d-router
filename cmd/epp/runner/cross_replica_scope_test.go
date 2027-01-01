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

package runner

import (
	"context"
	"encoding/json"
	"fmt"
	"sync/atomic"
	"testing"
	"time"

	"github.com/spf13/pflag"
	"github.com/stretchr/testify/require"
	ctrl "sigs.k8s.io/controller-runtime"

	"github.com/llm-d/llm-d-router/pkg/epp/engine"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	runserver "github.com/llm-d/llm-d-router/pkg/epp/server"
)

type orderedCrossReplicaSyncer struct {
	*recordingSyncer
	started              atomic.Bool
	startCount           atomic.Int32
	publishedBeforeStart chan string
}

func (s *orderedCrossReplicaSyncer) Start(context.Context) error {
	s.startCount.Add(1)
	s.started.Store(true)
	return nil
}

func (s *orderedCrossReplicaSyncer) Set(ctx context.Context, spec fwkdl.CrossReplicaSpec, id string) error {
	if !s.started.Load() {
		select {
		case s.publishedBeforeStart <- string(spec.StateKey):
		default:
		}
	}
	return s.recordingSyncer.Set(ctx, spec, id)
}

func TestEngineNew_PublishesBandDemandUnderScope(t *testing.T) {
	const syncerType = "band-demand-recording-syncer"
	syncer := newRecordingSyncer(syncerType)
	syncer.typedName.Type = syncerType
	fwkplugin.Register(syncerType, fwkplugin.StabilityBeta, func(_ string, _ *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
		return syncer, nil
	})
	t.Cleanup(func() {
		delete(fwkplugin.Registry, syncerType)
		delete(fwkplugin.RegistryMetadata, syncerType)
	})

	opts := runserver.NewOptions()
	opts.PoolNamespace = "test-ns"
	opts.PoolName = testPoolName
	opts.ConfigText = fmt.Sprintf(`apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
featureGates:
- flowControl
plugins:
- type: %s
flowControl:
  crossReplica:
    syncerPluginRef: %s
    syncInterval: 5ms
  priorityBands:
  - priority: 0
`, syncerType, syncerType)

	disc := &readyDiscovery{ready: make(chan struct{})}
	close(disc.ready)
	eng, err := engine.New(t.Context(), opts.Config, engine.WithEndpointDiscovery(disc))
	require.NoError(t, err)
	startCtx, cancel := context.WithCancel(t.Context())
	done := make(chan error, 1)
	go func() { done <- eng.Start(startCtx) }()
	t.Cleanup(func() {
		cancel()
		require.NoError(t, <-done)
	})

	require.Eventually(t, func() bool {
		return syncer.hasSet("flowcontrol-priorityband-demand:test-ns/"+testPoolName, "0")
	}, 2*time.Second, 10*time.Millisecond, "band demand should be published under the namespaced scope")
}

func TestSetup_StartsCrossReplicaSyncerBeforeFlowControlPublish(t *testing.T) {
	const syncerType = "ordered-cross-replica-syncer"
	base := newRecordingSyncer("shared")
	base.typedName.Type = syncerType
	syncer := &orderedCrossReplicaSyncer{
		recordingSyncer:      base,
		publishedBeforeStart: make(chan string, 1),
	}
	fwkplugin.Register(syncerType, fwkplugin.StabilityBeta, func(_ string, _ *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
		return syncer, nil
	})
	t.Cleanup(func() {
		delete(fwkplugin.Registry, syncerType)
		delete(fwkplugin.RegistryMetadata, syncerType)
	})

	server, _ := newDrainTestBackend(t, &atomic.Bool{})
	opts := newDrainTestOptions(server)
	fs := pflag.NewFlagSet(t.Name(), pflag.ContinueOnError)
	opts.AddFlags(fs)
	require.NoError(t, fs.Parse(nil))
	opts.PoolName = ""
	t.Setenv("POD_NAME", "test-pool-0")
	opts.ConfigText = fmt.Sprintf(`apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
featureGates:
- flowControl
plugins:
- type: %s
  name: shared
- type: inflight-load-producer
- type: random-picker
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: random-picker
dataLayer:
  crossReplica:
    syncerPluginRef: shared
    syncInterval: 5ms
flowControl:
  priorityBands:
  - priority: 0
  crossReplica:
    syncerPluginRef: shared
    syncInterval: 5ms
`, syncerType)
	require.NoError(t, opts.Validate())

	var beforeStart string
	r, _, _ := setupDrainTestRunnerWithManager(t.Context(), t, opts, func(*ctrl.Options) {
		select {
		case beforeStart = <-syncer.publishedBeforeStart:
		case <-time.After(150 * time.Millisecond):
		}
	})
	require.Empty(t, beforeStart, "flow-control publisher must not call Set before CrossReplicaStarter.Start")
	require.Same(t, syncer, r.PluginHandle.CrossReplicaSyncer())
	require.Equal(t, int32(1), syncer.startCount.Load(), "shared syncer must be started exactly once")
	require.Eventually(t, func() bool {
		return syncer.hasSet("flowcontrol-priorityband-demand:test-ns/test-pool", "0")
	}, 2*time.Second, 10*time.Millisecond)
}
