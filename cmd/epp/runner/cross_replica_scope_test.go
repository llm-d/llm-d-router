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
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/epp/datastore"
	"github.com/llm-d/llm-d-router/pkg/epp/engine"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	runserver "github.com/llm-d/llm-d-router/pkg/epp/server"
)

func TestInitAdmissionControl_PublishesBandDemandUnderScope(t *testing.T) {
	const syncerType = "band-demand-recording-syncer"
	syncer := newRecordingSyncer(syncerType)
	fwkplugin.Register(syncerType, fwkplugin.StabilityBeta, func(_ string, _ *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
		return syncer, nil
	})

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	opts := runserver.NewOptions()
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

	r := NewRunner()
	r.servingCtx, r.cancelServing = context.WithCancel(context.WithoutCancel(ctx))
	t.Cleanup(r.stopServing)
	rawConfig, err := r.parseConfigurationPhaseOne(ctx, opts)
	require.NoError(t, err)
	ds := datastore.NewDatastore(ctx, r.setupMetricsCollection(opts))
	eppConfig, err := r.parseConfigurationPhaseTwo(ctx, rawConfig, ds, opts.RefreshMetricsInterval)
	require.NoError(t, err)

	engine.InitAdmissionControl(r.servingCtx, &opts.Config, r.featureGates[flowcontrol.FeatureGate], eppConfig, &drainEndpointCandidates{}, testPoolName, "test-ns/"+testPoolName)

	require.Eventually(t, func() bool {
		return syncer.hasSet("flowcontrol-priorityband-demand:test-ns/"+testPoolName, "0")
	}, 2*time.Second, 10*time.Millisecond, "band demand should be published under the namespaced scope")
}
