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

package engine

import (
	"encoding/json"
	"maps"
	"slices"
	"strings"
	"testing"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/stretchr/testify/require"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkfc "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
)

// startupOnlySchedulingPlugins lists the in-tree plugins that only filter,
// score, or pick but are not rebuildable, with the reason.
var startupOnlySchedulingPlugins = map[string]string{
	"kv-compat-filter":           "its only parameter names the decider it reads",
	"mm-embeddings-cache-scorer": "its only parameter names the producer it reads",
}

// TestInTreeRebuildablePlugins checks that an in-tree plugin is registered as
// rebuildable exactly when it takes parameters and only the scheduler uses it.
func TestInTreeRebuildablePlugins(t *testing.T) {
	setInTreePluginEnv(t)
	for _, pluginType := range slices.Sorted(maps.Keys(snapshotInTreeRegistryMetadata(t))) {
		t.Run(strings.ReplaceAll(pluginType, "-", "_"), func(t *testing.T) {
			handle := inTreeHandle{
				Handle: fwkplugin.NewEppHandle(t.Context(), nil, fwkplugin.WithMetricsRecorder(prometheus.NewRegistry())),
				t:      t,
			}
			plugin := handle.Plugin(pluginType)
			factory := fwkplugin.Registry[pluginType]
			_, err := factory(pluginType, fwkplugin.StrictDecoder(json.RawMessage(`{"unknownParameter": true}`)), handle)
			takesParameters := err != nil
			reason, startupOnly := startupOnlySchedulingPlugins[pluginType]

			rebuildable := onlySchedules(plugin) && takesParameters && !startupOnly
			require.Equal(t, rebuildable, fwkplugin.IsRebuildable(pluginType),
				"register with RegisterRebuildable, or add to startupOnlySchedulingPlugins (reason: %q)", reason)
			if rebuildable {
				_, err := factory(pluginType, fwkplugin.StrictDecoder(json.RawMessage(bodylessTestParameters[pluginType])), handle)
				require.NoError(t, err, "a reload builds another instance on the same handle")
			}
		})
	}
}

// onlySchedules reports whether plugin is a filter, scorer, or picker that no
// other EPP component holds after startup.
func onlySchedules(plugin fwkplugin.Plugin) bool {
	switch plugin.(type) {
	case fwkrh.RequestHeaderProcessor, fwkrh.Responder, fwkrh.Screener, fwkrh.DataProducer, fwkrh.Admitter,
		fwkrh.PreRequest, fwkrh.ResponseHeaderProcessor, fwkrh.ResponseBodyProcessor,
		fwkfc.SaturationDetector, fwkfc.FairnessPolicy, fwkdl.Registrant, fwkdl.CrossReplicaContributor,
		fwkplugin.ReadinessChecker, fwkplugin.StateDumper, fwkplugin.Drainer, fwkplugin.Reconfigurable:
		return false
	case fwksched.Filter, fwksched.Scorer, fwksched.Picker:
		return true
	}
	return false
}
