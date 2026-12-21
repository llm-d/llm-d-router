/*
Copyright 2026 The Kubernetes Authors.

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
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/epp/datastore"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	runserver "github.com/llm-d/llm-d-router/pkg/epp/server"
	"sigs.k8s.io/yaml"
)

// repoRootFromRunner locates the repository root from cmd/epp/runner.
const repoRootFromRunner = "../../.."

// stableConfigsRelGlob matches every frozen plugin config relative to the repo root.
const stableConfigsRelGlob = "test/testdata/plugins/stable/v*/*.yaml"

// stableConfigsGlob matches every frozen plugin config, across major versions.
const stableConfigsGlob = repoRootFromRunner + "/" + stableConfigsRelGlob

// TestStablePluginConfigs loads every frozen config under test/testdata/plugins/stable/
// and fails if one no longer parses, no longer instantiates its plugins, references a
// plugin that is not registered as Stable, or pulls in a plugin that is not at least Beta.
//
// These configs are the written-down form of the promise made when a plugin is promoted
// to Stable: a configuration valid today stays valid for the whole major version. The
// files must not be edited to make this test pass — a failure means a stable plugin
// changed incompatibly. See test/testdata/plugins/stable/README.md.
func TestStablePluginConfigs(t *testing.T) {
	files, err := filepath.Glob(stableConfigsGlob)
	require.NoError(t, err, "failed to glob stable plugin configs")
	require.NotEmpty(t, files, "no stable plugin configs found at %s", stableConfigsGlob)

	for _, file := range files {
		t.Run(testName(file), func(t *testing.T) {
			configText, err := os.ReadFile(file)
			require.NoError(t, err, "failed to read %s", file)

			var header struct {
				APIVersion string `json:"apiVersion"`
			}
			require.NoError(t, yaml.Unmarshal(configText, &header), "failed to parse apiVersion from %s", file)
			require.Equal(t, "llm-d.ai/v1", header.APIVersion,
				"stable config %s must use apiVersion llm-d.ai/v1", file)

			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()

			opts := runserver.NewOptions()
			opts.ConfigText = string(configText)
			opts.PoolName = "stable-config-pool"
			// Stable configs must load on a default command line. Leaving this false
			// also asserts that no config here depends on an Alpha plugin.
			opts.AllowExperimentalPlugins = false

			r := NewRunner()
			rawConfig, err := r.parseConfigurationPhaseOne(ctx, opts)
			require.NoError(t, err, "stable config %s no longer parses", file)

			ds := datastore.NewDatastore(ctx, r.setupMetricsCollection(opts))
			_, err = r.parseConfigurationPhaseTwo(ctx, rawConfig, ds, opts.RefreshMetricsInterval)
			require.NoError(t, err, "stable config %s no longer instantiates its plugins", file)

			require.NoError(t, fwkplugin.ValidatePluginStability(r.PluginHandle, opts.AllowExperimentalPlugins),
				"stable config %s references a plugin that is not at least Beta", file)

			pluginType := strings.TrimSuffix(filepath.Base(file), ".yaml")
			meta, ok := fwkplugin.RegistryMetadata[pluginType]
			require.True(t, ok, "stable config %s covers plugin %s which is not in RegistryMetadata", file, pluginType)
			require.Equal(t, fwkplugin.StabilityStable, meta.Stability,
				"stable config %s covers plugin %s which is not registered as Stable", file, pluginType)
		})
	}
}

// testName renders a config path as "<version>/<plugin type>" so a failure names the
// plugin whose contract broke.
func testName(file string) string {
	return filepath.Join(filepath.Base(filepath.Dir(file)), filepath.Base(file))
}
