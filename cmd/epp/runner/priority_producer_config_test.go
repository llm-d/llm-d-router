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
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/epp/datastore"
	fcregistry "github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/registry"
	runserver "github.com/llm-d/llm-d-router/pkg/epp/server"
)

// qosContractPlugin is one qos-contract instance in report-only mode with the
// minimum valid parameters. qos-contract declares PriorityKey and TenantKey in
// Produces(), so two of them duplicate a request-override producer.
func qosContractPlugin(name string) string {
	return `- name: ` + name + `
  type: qos-contract
  parameters:
    mode: report-only
    classes:
    - {name: standard, priority: 10}
    defaultTeam:
      class: standard
`
}

const priorityProducerConfigBase = `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
`

// TestTwoPriorityProducersRejectedAtStartup verifies that the configuration path
// rejects a setup where two RequestHeaderProcessors produce PriorityKey, rather
// than letting the last one in plugin order silently win.
func TestTwoPriorityProducersRejectedAtStartup(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	opts := runserver.NewOptions()
	opts.ConfigText = priorityProducerConfigBase + qosContractPlugin("qos-a") + qosContractPlugin("qos-b")
	opts.PoolName = "qos-test-pool"
	opts.AllowExperimentalPlugins = true

	r := NewRunner()
	rawConfig, err := r.parseConfigurationPhaseOne(ctx, opts)
	require.NoError(t, err)

	ds := datastore.NewDatastore(ctx, r.setupMetricsCollection(opts))
	_, err = r.parseConfigurationPhaseTwo(ctx, rawConfig, ds, opts.RefreshMetricsInterval)
	require.ErrorContains(t, err, "requesthandling.PriorityKey")
	require.ErrorContains(t, err, "requesthandling.TenantKey")
	require.ErrorContains(t, err, "qos-a/qos-contract")
	require.ErrorContains(t, err, "qos-b/qos-contract")
}

// TestSinglePriorityProducerAcceptedAtStartup is the control: one qos-contract
// instance, the only producer of PriorityKey, must still load.
func TestSinglePriorityProducerAcceptedAtStartup(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	opts := runserver.NewOptions()
	opts.ConfigText = priorityProducerConfigBase + qosContractPlugin("qos-a")
	opts.PoolName = "qos-test-pool"
	opts.AllowExperimentalPlugins = true

	r := NewRunner()
	rawConfig, err := r.parseConfigurationPhaseOne(ctx, opts)
	require.NoError(t, err)

	ds := datastore.NewDatastore(ctx, r.setupMetricsCollection(opts))
	_, err = r.parseConfigurationPhaseTwo(ctx, rawConfig, ds, opts.RefreshMetricsInterval)
	require.NoError(t, err)
}

// TestQoSContractClassPrioritiesProvisionedAsBands covers a flow-control setup that relies on the
// default band templates: no priorityBands entry and no InferenceObjective at the qos-contract class
// priorities. Each class priority must have a band built from the matching template, and the band
// must survive a control-plane update that does not list it, as the InferenceObjective reconciler
// sends when no objective uses that priority.
func TestQoSContractClassPrioritiesProvisionedAsBands(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	opts := runserver.NewOptions()
	opts.ConfigText = `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
featureGates:
- flowControl
plugins:
- name: qos
  type: qos-contract
  parameters:
    mode: enforce-limits
    classes:
    - {name: critical, priority: 100}
    - {name: standard, priority: 10}
    - {name: batch, priority: -10}
    defaultTeam:
      class: standard
flowControl:
  defaultNegativePriorityBand:
    maxRequests: 7
`
	opts.PoolName = "qos-test-pool"
	opts.AllowExperimentalPlugins = true

	r := NewRunner()
	rawConfig, err := r.parseConfigurationPhaseOne(ctx, opts)
	require.NoError(t, err)
	ds := datastore.NewDatastore(ctx, r.setupMetricsCollection(opts))
	eppConfig, err := r.parseConfigurationPhaseTwo(ctx, rawConfig, ds, opts.RefreshMetricsInterval)
	require.NoError(t, err)

	_, _, plane, _ := r.initAdmissionControl(ctx, opts, eppConfig, &drainEndpointCandidates{}, "qos-test-pool", "test-ns/qos-test-pool")
	registry, ok := plane.(*fcregistry.FlowRegistry)
	require.True(t, ok, "flow control should be enabled")
	registry.ApplyDesiredPriorities(map[int]struct{}{})

	assert.ElementsMatch(t, []int{100, 10, 0, -10}, registry.AllOrderedPriorityLevels())
	batch, err := registry.CapacitySnapshot(-10)
	require.NoError(t, err)
	assert.Equal(t, uint64(7), batch.Band.CapacityRequests, "batch band should use defaultNegativePriorityBand")
}
