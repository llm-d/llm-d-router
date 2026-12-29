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
	"net"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/spf13/pflag"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/labels"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	runserver "github.com/llm-d/llm-d-router/pkg/epp/server"
)

// validateConfigBase is test/e2e/artifacts/config/sim-epp-config.yaml.
const validateConfigBase = `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- type: approx-prefix-cache-producer
  parameters:
    maxPrefixTokensToMatch: 16384
    lruCapacityPerServer: 31250
- type: prefix-cache-scorer
- type: decode-filter
- type: max-score-picker
- type: single-profile-handler
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: decode-filter
  - pluginRef: max-score-picker
  - pluginRef: prefix-cache-scorer
    weight: 2
`

const anonymousPeersType = "anonymous-peer-discovery"

// anonymousPeers is a PeerDiscovery that does not implement SelfIdentifier.
type anonymousPeers struct{ fwkdl.PeerDiscovery }

func (anonymousPeers) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: anonymousPeersType, Name: "peers"}
}

func TestValidateConfig(t *testing.T) {
	fwkplugin.Register(anonymousPeersType, fwkplugin.StabilityBeta, func(string, *json.Decoder, fwkplugin.Handle) (fwkplugin.Plugin, error) {
		return anonymousPeers{}, nil
	})
	t.Cleanup(func() {
		delete(fwkplugin.Registry, anonymousPeersType)
		delete(fwkplugin.RegistryMetadata, anonymousPeersType)
	})
	// k8s-peer-discovery rejects a namespace that differs from NAMESPACE.
	t.Setenv("NAMESPACE", "")
	require.NoError(t, os.Unsetenv("NAMESPACE"))
	// --validate-config runs offline without POD_NAME (including with --endpoint-selector).
	t.Setenv("POD_NAME", "")
	require.NoError(t, os.Unsetenv("POD_NAME"))

	endpointsFile := filepath.Join(t.TempDir(), "endpoints.yaml")
	require.NoError(t, os.WriteFile(endpointsFile, []byte(`endpoints:
- name: e0
  address: 127.0.0.1
  port: "8000"
`), 0o600))

	invalidObjectivesFile := filepath.Join(t.TempDir(), "objectives.yaml")
	require.NoError(t, os.WriteFile(invalidObjectivesFile, []byte("objectives:\n- priority: 10\n"), 0o600))

	fileDiscoveryConfig := editBase(t, "plugins:\n- type: approx-prefix-cache-producer",
		"plugins:\n- name: file-disc\n  type: file-discovery\n  parameters:\n    path: "+endpointsFile+
			"\n- type: approx-prefix-cache-producer") + `dataLayer:
  discovery:
    endpoints:
      pluginRef: file-disc
`

	// fileDiscoverySyncerConfig returns the plugins and dataLayer block of
	// fileDiscoveryConfig plus a plugin named syncer, defined by syncerPlugin.
	// flowControl.crossReplica references it when flowControl is set, and
	// dataLayer.crossReplica otherwise.
	fileDiscoverySyncerConfig := func(syncerPlugin string, flowControl bool) string {
		header, tail := "", "  crossReplica:\n    syncerPluginRef: syncer\n"
		if flowControl {
			header, tail = "featureGates:\n- flowControl\n", "flowControl:\n  crossReplica:\n    syncerPluginRef: syncer\n"
		}
		return editBase(t, "kind: EndpointPickerConfig\nplugins:\n- type: approx-prefix-cache-producer",
			"kind: EndpointPickerConfig\n"+header+"plugins:\n- name: file-disc\n  type: file-discovery\n  parameters:\n    path: "+endpointsFile+
				"\n- name: syncer\n  "+syncerPlugin+
				"\n- type: approx-prefix-cache-producer") + `dataLayer:
  discovery:
    endpoints:
      pluginRef: file-disc
` + tail
	}
	const p2pSyncerPlugin = "type: p2p-syncer\n  parameters:\n    port: \"9010\""
	const redisSyncerPlugin = "type: redis-syncer"

	peersConfig := func(ref string) string {
		return editBase(t, "plugins:\n- type: approx-prefix-cache-producer",
			"plugins:\n- name: peers\n  type: k8s-peer-discovery\n  parameters:\n    selector: app=epp\n    port: \"9002\"\n    namespace: peer-ns"+
				"\n- type: approx-prefix-cache-producer") + `dataLayer:
  discovery:
    peers:
      pluginRef: ` + ref + "\n"
	}

	sharedScrapesConfig := func(syncInterval string) string {
		return strings.Replace(peersConfig("peers"), "plugins:\n",
			"plugins:\n- type: metrics-data-source\n- type: core-metrics-extractor\n  parameters:\n    syncCrossReplicaState: true\n- "+p2pSyncerPlugin+"\n", 1) +
			"  crossReplica:\n    syncerPluginRef: p2p-syncer\n    syncInterval: " + syncInterval +
			"\n  sources:\n  - pluginRef: metrics-data-source\n    extractors:\n    - pluginRef: core-metrics-extractor\n"
	}

	k8sDiscoveryConfig := kubernetesDiscoveryConfig(t)

	evictionConfig := func(enableFlowControlGate bool) string {
		var sb strings.Builder
		if enableFlowControlGate {
			sb.WriteString(editBase(t, "kind: EndpointPickerConfig\n", "kind: EndpointPickerConfig\nfeatureGates:\n- flowControl\n"))
		} else {
			sb.WriteString(validateConfigBase)
		}
		sb.WriteString("flowControl:\n  enableEviction: true\n")
		return sb.String()
	}

	tests := []struct {
		name                string
		configText          string
		poolName            string
		poolNamespace       string
		endpointSelector    string
		endpointTargetPorts []int
		objectivesFile      string
		allowAlpha          bool
		wantErr             string
	}{
		{
			name:       "valid config",
			configText: validateConfigBase,
			poolName:   "epp",
		},
		{
			name:                "valid config with endpoint selector offline without POD_NAME",
			configText:          validateConfigBase,
			endpointSelector:    "app=vllm",
			endpointTargetPorts: []int{8000},
		},
		{
			name:       "valid config with file discovery",
			configText: fileDiscoveryConfig,
		},
		{
			name:       "unregistered plugin type",
			configText: editBase(t, "type: max-score-picker", "type: max-score-pickr"),
			poolName:   "epp",
			wantErr:    "plugin type 'max-score-pickr' is not registered",
		},
		{
			name:       "profile references an undefined plugin",
			configText: editBase(t, "pluginRef: decode-filter", "pluginRef: no-such-plugin"),
			poolName:   "epp",
			wantErr:    "no-such-plugin",
		},
		{
			name:       "kubernetes mode without pool-name or endpoint-selector",
			configText: validateConfigBase,
			wantErr:    "either pool-name or endpoint-selector must be set",
		},
		{
			name:           "objectives_file_with_inference_pool",
			configText:     validateConfigBase,
			poolName:       "epp",
			objectivesFile: invalidObjectivesFile,
			wantErr:        "objectives-file requires file discovery or endpoint-selector",
		},
		{
			name:                "invalid_objectives_file_with_endpoint_selector",
			configText:          validateConfigBase,
			endpointSelector:    "app=vllm",
			endpointTargetPorts: []int{8000},
			objectivesFile:      invalidObjectivesFile,
			wantErr:             "objective 0: name is required",
		},
		{
			name:           "invalid objectives file with file discovery",
			configText:     fileDiscoveryConfig,
			objectivesFile: invalidObjectivesFile,
			wantErr:        "objective 0: name is required",
		},
		{
			name:           "missing objectives file with file discovery",
			configText:     fileDiscoveryConfig,
			objectivesFile: filepath.Join(t.TempDir(), "missing.yaml"),
			wantErr:        "missing.yaml",
		},
		{
			name:       "data_layer_p2p_syncer_with_file_discovery",
			configText: fileDiscoverySyncerConfig(p2pSyncerPlugin, false),
			allowAlpha: true,
			wantErr:    `cross-replica syncer "syncer" consumes the peer set, but peer discovery needs Kubernetes discovery`,
		},
		{
			name:       "flow_control_p2p_syncer_with_file_discovery",
			configText: fileDiscoverySyncerConfig(p2pSyncerPlugin, true),
			allowAlpha: true,
			wantErr:    `cross-replica syncer "syncer" consumes the peer set, but peer discovery needs Kubernetes discovery`,
		},
		{
			name:       "data_layer_redis_syncer_with_file_discovery",
			configText: fileDiscoverySyncerConfig(redisSyncerPlugin, false),
			allowAlpha: true,
		},
		{
			name:       "flow_control_redis_syncer_with_file_discovery",
			configText: fileDiscoverySyncerConfig(redisSyncerPlugin, true),
			allowAlpha: true,
		},
		{
			name:       "peer discovery references an undefined plugin",
			configText: peersConfig("no-such-peers"),
			poolName:   "epp",
			wantErr:    `peerDiscovery: no plugin found with name "no-such-peers"`,
		},
		{
			name:       "peer discovery references a plugin that is not a PeerDiscovery",
			configText: peersConfig("decode-filter"),
			poolName:   "epp",
			wantErr:    `peerDiscovery: plugin "decode-filter" does not implement PeerDiscovery`,
		},
		{
			name:          "peer discovery namespace differs from the pool namespace",
			configText:    peersConfig("peers"),
			poolName:      "epp",
			poolNamespace: "pool-ns",
			wantErr:       `namespace "peer-ns" must match pool namespace "pool-ns"`,
		},
		{
			name: "dns_peer_discovery_with_p2p_syncer",
			configText: editBase(t, "plugins:\n- type: approx-prefix-cache-producer",
				"plugins:\n- name: peers\n  type: dns-peer-discovery\n  parameters:\n    hostname: epp-peers\n    port: \"9010\""+
					"\n- name: syncer\n  "+p2pSyncerPlugin+"\n- type: approx-prefix-cache-producer") +
				"dataLayer:\n  discovery:\n    peers:\n      pluginRef: peers\n  crossReplica:\n    syncerPluginRef: syncer\n",
			poolName:   "epp",
			allowAlpha: true,
		},
		{
			name:          "shared scrapes at the sync interval of the chart",
			configText:    sharedScrapesConfig("20ms"),
			poolName:      "epp",
			poolNamespace: "peer-ns",
			allowAlpha:    true,
		},
		{
			name:          "shared scrapes older than the staleness threshold",
			configText:    sharedScrapesConfig("200ms"),
			poolName:      "epp",
			poolNamespace: "peer-ns",
			allowAlpha:    true,
			wantErr:       "metricsStalenessThreshold of plugin utilization-detector is 200ms",
		},
		{
			// Every replica scrapes every endpoint then, whatever the sync interval.
			name:          "peer discovery that does not report the replica's own ID",
			configText:    strings.Replace(sharedScrapesConfig("200ms"), "type: k8s-peer-discovery", "type: "+anonymousPeersType, 1),
			poolName:      "epp",
			poolNamespace: "peer-ns",
			allowAlpha:    true,
		},
		{
			// A Kubernetes-backed discovery plugin runs under the controller
			// manager, so validation accepts it without pool-name.
			name:       "kubernetes_backed_discovery_plugin",
			configText: k8sDiscoveryConfig,
			allowAlpha: true,
		},
		{
			name:       "eviction_enabled_without_allow_experimental_plugins",
			configText: evictionConfig(true),
			poolName:   "epp",
		},
		{
			name:       "eviction_enabled_with_flow_control_gate_off",
			configText: evictionConfig(false),
			poolName:   "epp",
		},
		{
			name: "eviction_enabled_with_colliding_user_plugin_name",
			configText: `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
featureGates:
- flowControl
plugins:
- name: sheddable-eviction-filter
  type: max-score-picker
- type: single-profile-handler
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: sheddable-eviction-filter
flowControl:
  enableEviction: true
`,
			poolName: "epp",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()

			opts := runserver.NewOptions()
			opts.ConfigText = tc.configText
			opts.PoolName = tc.poolName
			opts.PoolNamespace = tc.poolNamespace
			if tc.endpointSelector != "" {
				sel, err := labels.Parse(tc.endpointSelector)
				require.NoError(t, err)
				opts.EndpointSelector = sel
			}
			opts.EndpointTargetPorts = tc.endpointTargetPorts
			opts.ObjectivesFile = tc.objectivesFile
			opts.AllowExperimentalPlugins = tc.allowAlpha
			opts.ValidateConfig = true

			r := NewRunner()
			rawConfig, err := r.parseConfigurationPhaseOne(ctx, opts)
			require.NoError(t, err)

			err = r.validateConfig(ctx, opts, rawConfig)
			if tc.wantErr == "" {
				require.NoError(t, err)
				return
			}
			require.ErrorContains(t, err, tc.wantErr)
		})
	}
}

// TestRunValidateConfig drives --validate-config through Run, which main turns
// into the exit code: a nil error exits 0 and any error exits 1.
func TestRunValidateConfig(t *testing.T) {
	health := editBase(t, "- type: decode-filter", "- type: decode-filter\n- type: model-inference-health\n- type: models-responder")
	source := strings.Replace(health, "- type: models-responder", "- type: models-responder\n- {type: models-data-source, name: discovery, parameters: {interval: 10s}}", 1)
	bound := source + "dataLayer: {sources: [{pluginRef: discovery}]}\n"
	duplicate := strings.Replace(source, "- type: models-responder", "- {type: models-data-source, name: other}", 1) +
		"dataLayer: {sources: [{pluginRef: discovery}, {pluginRef: other}]}\n"
	alpha := []string{"--pool-name=epp", "--allow-experimental-plugins=true"}
	tests := []struct {
		name         string
		configText   string
		fileRevision string
		args         []string
		wantErr      string
	}{
		{
			name:       "valid config",
			configText: validateConfigBase,
			args:       []string{"--pool-name=epp"},
		},
		{name: "health_bound_source", configText: bound, args: alpha},
		{name: "health_without_responder", configText: strings.Replace(bound, "- type: models-responder", "", 1), args: alpha},
		{name: "health_alone", configText: strings.Replace(health, "- type: models-responder", "", 1), args: alpha, wantErr: "model-inference-health requires"},
		{name: "health_missing_source", configText: health, args: alpha, wantErr: "model-inference-health requires"},
		{name: "health_unbound_source", configText: source, args: alpha, wantErr: "model-inference-health requires"},
		{name: "health_multiple_sources", configText: duplicate, args: alpha, wantErr: "exactly one models-data-source"},
		{name: "health_missing_interval", configText: strings.Replace(bound, "interval: 10s", "", 1), args: alpha, wantErr: "positive interval"},
		{name: "responder_only", configText: strings.Replace(health, "- type: model-inference-health", "", 1), args: alpha},
		{
			name:         "matching_startup_revision",
			configText:   validateConfigBase,
			fileRevision: "expected",
			args:         []string{"--pool-name=epp", "--watch-config-file"},
		},
		{
			name:         "stale_startup_revision",
			configText:   validateConfigBase,
			fileRevision: "stale",
			args:         []string{"--pool-name=epp", "--watch-config-file"},
			wantErr:      `expected startup config revision "expected", found revision "stale"`,
		},
		{
			name:       "invalid config",
			configText: editBase(t, "type: max-score-picker", "type: max-score-pickr"),
			args:       []string{"--pool-name=epp"},
			wantErr:    "plugin type 'max-score-pickr' is not registered",
		},
		{
			name:       "kubernetes mode without pool-name or endpoint-selector",
			configText: validateConfigBase,
			wantErr:    "either pool-name or endpoint-selector must be set",
		},
		{
			name:       "endpointslice_discovery_with_leader_election_without_pool_name",
			configText: kubernetesDiscoveryConfig(t),
			args:       []string{"--allow-experimental-plugins", "--ha-enable-leader-election"},
		},
		{
			name:       "eviction_enabled_without_allow_experimental_plugins",
			configText: editBase(t, "kind: EndpointPickerConfig\n", "kind: EndpointPickerConfig\nfeatureGates:\n- flowControl\n") + "flowControl:\n  enableEviction: true\n",
			args:       []string{"--pool-name=epp"},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			// Run parses os.Args into the global pflag.CommandLine, so each case
			// gets its own arguments and a fresh flag set.
			origArgs, origFlags := os.Args, pflag.CommandLine
			t.Cleanup(func() { os.Args, pflag.CommandLine = origArgs, origFlags })
			ctx := t.Context()
			configArg := "--config-text=" + tc.configText
			if tc.fileRevision != "" {
				t.Setenv("EPP_STARTUP_CONFIG_REVISION", "expected")
				path := filepath.Join(t.TempDir(), "config.yaml")
				config := "# llm-d-startup-config-revision: " + tc.fileRevision + "\n" + tc.configText
				require.NoError(t, os.WriteFile(path, []byte(config), 0o600))
				configArg = "--config-file=" + path
				var cancel context.CancelFunc
				ctx, cancel = context.WithTimeout(ctx, 5*time.Second)
				defer cancel()
			}
			os.Args = append([]string{"epp", "--validate-config", "--tracing=false", configArg}, tc.args...)
			pflag.CommandLine = pflag.NewFlagSet("epp", pflag.ContinueOnError)

			err := NewRunner().Run(ctx)
			if tc.wantErr == "" {
				require.NoError(t, err)
				return
			}
			require.ErrorContains(t, err, tc.wantErr)
		})
	}
}

// A running EPP holds the p2p-syncer port, so validating the same
// configuration next to it must not open that port.
func TestRunValidateConfigP2PSyncerPortInUse(t *testing.T) {
	held, err := net.Listen("tcp", ":0")
	require.NoError(t, err)
	t.Cleanup(func() { _ = held.Close() })
	_, port, err := net.SplitHostPort(held.Addr().String())
	require.NoError(t, err)

	peers := "- name: peers\n  type: k8s-peer-discovery\n  parameters:\n    selector: app=epp\n    namespace: default\n    port: \"" + port + "\"\n"
	syncer := "- name: p2p\n  type: p2p-syncer\n  parameters:\n    port: \"" + port + "\"\n"
	configText := editBase(t, "plugins:\n- type: approx-prefix-cache-producer", "plugins:\n"+peers+syncer+"- type: approx-prefix-cache-producer") +
		"dataLayer:\n  discovery:\n    peers:\n      pluginRef: peers\n  crossReplica:\n    syncerPluginRef: p2p\n"

	origArgs, origFlags := os.Args, pflag.CommandLine
	t.Cleanup(func() { os.Args, pflag.CommandLine = origArgs, origFlags })
	os.Args = []string{"epp", "--validate-config", "--tracing=false", "--allow-experimental-plugins=true",
		"--pool-name=epp", "--config-text=" + configText}
	pflag.CommandLine = pflag.NewFlagSet("epp", pflag.ContinueOnError)

	require.NoError(t, NewRunner().Run(context.Background()))
}

// kubernetesDiscoveryConfig returns a valid config using endpointslice-discovery.
func kubernetesDiscoveryConfig(t *testing.T) string {
	t.Helper()
	return editBase(t, "plugins:\n- type: approx-prefix-cache-producer",
		"plugins:\n- name: slices\n  type: endpointslice-discovery\n  parameters:\n    namespace: default\n    selector: kubernetes.io/service-name=model-server\n    portName: http"+
			"\n- type: approx-prefix-cache-producer") + `dataLayer:
  discovery:
    endpoints:
      pluginRef: slices
`
}

// editBase replaces old in validateConfigBase, which must contain it exactly once.
func editBase(t *testing.T, old, replacement string) string {
	t.Helper()
	require.Equal(t, 1, strings.Count(validateConfigBase, old), "%q must occur exactly once", old)
	return strings.Replace(validateConfigBase, old, replacement, 1)
}
