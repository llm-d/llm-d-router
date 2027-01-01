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
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"

	"github.com/go-logr/logr/funcr"
	"github.com/prometheus/client_golang/prometheus"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"
	"sigs.k8s.io/controller-runtime/pkg/log"
	ctrlmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/epp/config/loader"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/fairness/weightedfairshare"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/profilehandler/single"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
	"github.com/llm-d/llm-d-router/pkg/epp/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/scheduling/decisionhistory"
	runserver "github.com/llm-d/llm-d-router/pkg/epp/server"
)

type reloadTestPicker struct {
	name   string
	target string
}

func (p *reloadTestPicker) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "reload-test-picker", Name: p.name}
}

func (p *reloadTestPicker) Pick(_ context.Context, candidates []*fwksched.ScoredEndpoint) *fwksched.ProfileRunResult {
	for _, candidate := range candidates {
		if candidate.GetMetadata().ID.Name == p.target {
			return &fwksched.ProfileRunResult{TargetEndpoints: []fwksched.Endpoint{candidate.Endpoint}}
		}
	}
	return nil
}

const reloadTestConfig = `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: picker-a
  type: reload-test-picker
- name: picker-b
  type: reload-test-picker
- name: handler
  type: single-profile-handler
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: picker-a
`

func TestConfigFileReloadChangesPicker(t *testing.T) {
	r, path, selectedEndpoint := runConfigWatcherForTest(t)
	require.Equal(t, "endpoint-a", selectedEndpoint())

	reloadConfigWithSecondPicker(t, r, path)
	require.Equal(t, "endpoint-b", selectedEndpoint())
}

// TestConfigFileReloadKeepsDecisionRecorder checks that a scheduler built by a
// config reload records into the same decision history as the startup one.
func TestConfigFileReloadKeepsDecisionRecorder(t *testing.T) {
	r, path, selectedEndpoint := runConfigWatcherForTest(t)
	require.Equal(t, "endpoint-a", selectedEndpoint())
	require.Len(t, r.decisionRecorder.Snapshot(), 1)

	reloadConfigWithSecondPicker(t, r, path)
	require.Equal(t, "endpoint-b", selectedEndpoint())
	decisions := r.decisionRecorder.Snapshot()
	require.Len(t, decisions, 2)
	require.Equal(t, "/endpoint-b", decisions[0].TargetEndpoint)
	require.Equal(t, "/endpoint-a", decisions[1].TargetEndpoint)
}

func TestConfigFileReloadFallsBackToPolling(t *testing.T) {
	metrics.Register()
	synctest.Test(t, func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		dir := filepath.Join(t.TempDir(), "config")
		path := filepath.Join(dir, "config.yaml")
		require.NoError(t, os.Mkdir(dir, 0o700))
		require.NoError(t, os.WriteFile(path, []byte(reloadTestConfig), 0o600))
		r, opts, selectedEndpoint := newConfigWatcherTestRunner(ctx, t, path)

		// Make registering the directory watch fail after the startup config is loaded.
		require.NoError(t, os.Rename(dir, dir+".old"))
		watchErrors := reloadCounter(t, "watch_error")
		done := make(chan error, 1)
		go func() { done <- r.runConfigWatcher(ctx, opts) }()
		synctest.Wait()
		select {
		case err := <-done:
			t.Fatalf("watcher returned after setup failed: %v", err)
		default:
		}
		require.Equal(t, watchErrors+1, reloadCounter(t, "watch_error"))
		require.Equal(t, "endpoint-a", selectedEndpoint())

		require.NoError(t, os.Rename(dir+".old", dir))
		candidate := strings.Replace(reloadTestConfig, "pluginRef: picker-a", "pluginRef: picker-b", 1)
		require.NoError(t, os.WriteFile(path, []byte(candidate), 0o600))
		time.Sleep(time.Minute)
		synctest.Wait()
		require.Equal(t, uint64(2), r.reloadableScheduler.Generation())
		require.Equal(t, "endpoint-b", selectedEndpoint())

		unsupported := reloadCounter(t, "unsupported")
		candidate = strings.Replace(candidate, "name: default", "name: renamed", 1)
		require.NoError(t, os.WriteFile(path, []byte(candidate), 0o600))
		time.Sleep(time.Minute)
		synctest.Wait()
		require.Equal(t, unsupported+1, reloadCounter(t, "unsupported"))
		require.Equal(t, uint64(2), r.reloadableScheduler.Generation())
		require.Equal(t, "endpoint-b", selectedEndpoint())
		require.Equal(t, watchErrors+1, reloadCounter(t, "watch_error"))

		cancel()
		synctest.Wait()
		select {
		case err := <-done:
			require.NoError(t, err)
		default:
			t.Fatal("config poller did not stop")
		}
	})
}

func reloadConfigWithSecondPicker(t *testing.T, r *Runner, path string) {
	t.Helper()
	candidate := strings.Replace(reloadTestConfig, "pluginRef: picker-a", "pluginRef: picker-b", 1)
	stagedPath := path + ".new"
	require.NoError(t, os.WriteFile(stagedPath, []byte(candidate), 0o600))
	require.NoError(t, os.Rename(stagedPath, path))
	require.Eventually(t, func() bool { return r.reloadableScheduler.Generation() == 2 }, 3*time.Second, 10*time.Millisecond)
}

func TestConfigFileRejectsFailedReloads(t *testing.T) {
	metrics.Register()
	for _, tt := range []struct {
		result string
		update func(string) error
	}{
		{result: "unsupported", update: func(path string) error {
			candidate := strings.Replace(reloadTestConfig, "name: default", "name: renamed", 1)
			return os.WriteFile(path, []byte(candidate), 0o600)
		}},
		{result: "invalid", update: func(path string) error {
			return os.WriteFile(path, []byte("schedulingProfiles: [\n"), 0o600)
		}},
		{result: "read_error", update: func(path string) error {
			oversized := reloadTestConfig + "#" + strings.Repeat("x", 1<<20)
			return os.WriteFile(path, []byte(oversized), 0o600)
		}},
	} {
		t.Run(tt.result, func(t *testing.T) {
			r, path, selectedEndpoint := runConfigWatcherForTest(t)
			reloadConfigWithSecondPicker(t, r, path)
			before := reloadCounter(t, tt.result)
			generation := r.reloadableScheduler.Generation()

			require.NoError(t, tt.update(path))
			require.Eventually(t, func() bool {
				return reloadCounter(t, tt.result) > before
			}, 3*time.Second, 10*time.Millisecond)
			require.Equal(t, generation, r.reloadableScheduler.Generation())
			require.Equal(t, "endpoint-b", selectedEndpoint())
		})
	}
}

// reloadTestKnob is a Reconfigurable plugin whose level changes on reload.
type reloadTestKnob struct {
	level atomic.Int64
}

func (k *reloadTestKnob) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "reload-test-knob", Name: "knob"}
}

func (k *reloadTestKnob) PrepareReconfigure(parameters *json.Decoder) (func(), error) {
	var p struct {
		Level int64 `json:"level"`
	}
	if err := parameters.Decode(&p); err != nil {
		return nil, err
	}
	return func() { k.level.Store(p.Level) }, nil
}

// TestConfigFileReloadAppliesReconfigurablePlugin checks that the watcher
// applies a Reconfigurable plugin's new parameters along with the scheduler.
func TestConfigFileReloadAppliesReconfigurablePlugin(t *testing.T) {
	configText := strings.Replace(reloadTestConfig, "- name: handler\n",
		"- name: knob\n  type: reload-test-knob\n  parameters:\n    level: 1\n- name: handler\n", 1)
	knob := &reloadTestKnob{}
	knob.level.Store(1)
	r, path, _ := runConfigWatcherWithConfig(t, configText, map[string]fwkplugin.Plugin{"knob": knob})

	candidate := strings.Replace(configText, "level: 1", "level: 7", 1)
	require.NoError(t, os.WriteFile(path+".new", []byte(candidate), 0o600))
	require.NoError(t, os.Rename(path+".new", path))
	require.Eventually(t, func() bool { return r.reloadableScheduler.Generation() == 2 }, 3*time.Second, 10*time.Millisecond)
	require.Equal(t, int64(7), knob.level.Load())
}

func TestConfigFileReloadFlowWeights(t *testing.T) {
	const params = `{"flowWeights":{"alpha":1}}`
	reg := prometheus.NewRegistry()
	handle := fwkplugin.NewEppHandle(t.Context(), nil, fwkplugin.WithMetricsRecorder(reg))
	policy, err := weightedfairshare.WeightedFairShareFairnessPolicyFactory("fair", fwkplugin.StrictDecoder([]byte(params)), handle)
	require.NoError(t, err)
	spec := fmt.Sprintf("- name: fair\n  type: %s\n  parameters: %s\n", policy.TypedName().Type, params)
	configText := strings.Replace(reloadTestConfig, "- name: handler\n", spec+"- name: handler\n", 1)
	r, path, _ := runConfigWatcherWithConfig(t, configText, map[string]fwkplugin.Plugin{"fair": policy})

	processor := policy.(fwkrh.ResponseBodyProcessor)
	req := &fwksched.InferenceRequest{FairnessID: "alpha"}
	resp := &fwkrh.Response{EndOfStream: true}
	resp.Usage.PromptTokens = 300
	processor.ResponseBody(t.Context(), req, resp, nil)
	candidate := strings.Replace(configText, `"alpha":1`, `"alpha":3`, 1)
	require.NoError(t, os.WriteFile(path+".new", []byte(candidate), 0o600))
	require.NoError(t, os.Rename(path+".new", path))
	require.Eventually(t, func() bool { return r.reloadableScheduler.Generation() == 2 }, 3*time.Second, 10*time.Millisecond)

	processor.ResponseBody(t.Context(), req, resp, nil)
	families, err := reg.Gather()
	require.NoError(t, err)
	for _, family := range families {
		if family.GetName() == "llm_d_epp_weighted_fair_share_virtual_service" {
			require.Len(t, family.Metric, 1)
			require.Equal(t, 400.0, family.Metric[0].GetGauge().GetValue(), "300/1 + 300/3")
			return
		}
	}
	t.Fatal("missing virtual service metric")
}

func reloadCounter(t *testing.T, result string) float64 {
	t.Helper()
	families, err := ctrlmetrics.Registry.Gather()
	require.NoError(t, err)
	for _, family := range families {
		if family.GetName() != "llm_d_epp_config_reload_total" {
			continue
		}
		for _, metric := range family.GetMetric() {
			for _, label := range metric.GetLabel() {
				if label.GetName() == "result" && label.GetValue() == result {
					return metric.GetCounter().GetValue()
				}
			}
		}
	}
	return 0
}

func runConfigWatcherForTest(t *testing.T) (*Runner, string, func() string) {
	t.Helper()
	return runConfigWatcherWithConfig(t, reloadTestConfig, nil)
}

// runConfigWatcherWithConfig starts the watcher on configText, with extra
// plugins registered in the handle by name.
func runConfigWatcherWithConfig(t *testing.T, configText string, extra map[string]fwkplugin.Plugin) (*Runner, string, func() string) {
	t.Helper()
	dir := t.TempDir()
	path := filepath.Join(dir, "config.yaml")
	require.NoError(t, os.WriteFile(path, []byte(configText), 0o600))

	watchReady := make(chan struct{})
	logger := funcr.New(func(_, args string) {
		if strings.Contains(args, "watching config file for scheduling profile changes") {
			close(watchReady)
		}
	}, funcr.Options{})
	ctx := log.IntoContext(t.Context(), logger)
	r, opts, selectedEndpoint := newConfigWatcherTestRunnerWithConfig(ctx, t, path, configText, extra)
	done := make(chan error, 1)
	go func() {
		done <- r.runConfigWatcher(ctx, opts)
	}()
	t.Cleanup(func() {
		select {
		case err := <-done:
			require.NoError(t, err)
		case <-time.After(time.Second):
			t.Error("config watcher did not stop")
		}
	})
	select {
	case <-watchReady:
	case <-time.After(time.Second):
		t.Fatal("config watcher did not start")
	}
	return r, path, selectedEndpoint
}

func newConfigWatcherTestRunner(ctx context.Context, t *testing.T, path string) (*Runner, *runserver.Options, func() string) {
	t.Helper()
	return newConfigWatcherTestRunnerWithConfig(ctx, t, path, reloadTestConfig, nil)
}

func newConfigWatcherTestRunnerWithConfig(ctx context.Context, t *testing.T, path, configText string,
	extra map[string]fwkplugin.Plugin) (*Runner, *runserver.Options, func() string) {
	t.Helper()
	startup, _, err := loader.LoadRawConfig([]byte(configText), logging.NewTestLogger())
	require.NoError(t, err)
	pickerA := &reloadTestPicker{name: "picker-a", target: "endpoint-a"}
	pickerB := &reloadTestPicker{name: "picker-b", target: "endpoint-b"}
	handle := fwkplugin.NewEppHandle(ctx, nil)
	handle.AddPlugin("picker-a", pickerA)
	handle.AddPlugin("picker-b", pickerB)
	profileHandler := single.NewSingleProfileHandler()
	handle.AddPlugin("handler", profileHandler)
	for name, plugin := range extra {
		handle.AddPlugin(name, plugin)
	}
	initialProfile := scheduling.NewSchedulerProfile().WithPicker(pickerA)
	recorder := decisionhistory.NewRecorder(8, 1)
	initial := scheduling.NewSchedulerWithConfig(scheduling.NewSchedulerConfig(profileHandler,
		map[string]fwksched.SchedulerProfile{"default": initialProfile})).WithDecisionRecorder(recorder)
	r := &Runner{
		rawConfig:           startup,
		startupSourceConfig: startup.DeepCopy(),
		startupConfigBytes:  []byte(configText),
		PluginHandle:        handle,
		decisionRecorder:    recorder,
	}
	opts := runserver.NewOptions()
	opts.ConfigFile = path
	opts.WatchConfigFile = true
	runtimeScheduler := r.newRuntimeScheduler(opts, initial)
	require.NotNil(t, r.reloadableScheduler)

	endpoints := []fwksched.Endpoint{
		fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: types.NamespacedName{Name: "endpoint-a"}}, nil, nil),
		fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: types.NamespacedName{Name: "endpoint-b"}}, nil, nil),
	}
	selectedEndpoint := func() string {
		result, err := runtimeScheduler.Schedule(ctx, &fwksched.InferenceRequest{}, endpoints)
		require.NoError(t, err)
		return result.ProfileResults[result.PrimaryProfileName].TargetEndpoints[0].GetMetadata().ID.Name
	}
	return r, opts, selectedEndpoint
}

func TestConfigWatcherStopsAfterFileDiscoveryFailure(t *testing.T) {
	dir := t.TempDir()
	endpointsPath := filepath.Join(dir, "endpoints.yaml")
	require.NoError(t, os.WriteFile(endpointsPath, []byte("endpoints: [\n"), 0o600))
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
- name: max-score-picker
  type: max-score-picker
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
	configPath := filepath.Join(dir, "config.yaml")
	require.NoError(t, os.WriteFile(configPath, []byte(configText), 0o600))

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	opts := runserver.NewOptions()
	opts.ConfigFile = configPath
	opts.WatchConfigFile = true
	opts.MetricsPort = 0
	r := NewRunner()
	rawConfig, err := r.parseConfigurationPhaseOne(ctx, opts)
	require.NoError(t, err)
	err = r.runWithFileDiscovery(ctx, opts, rawConfig)
	require.ErrorContains(t, err, "discovery")
	require.Equal(t, uint64(1), r.reloadableScheduler.Generation())

	candidate := strings.Replace(configText, "pluginRef: random-picker", "pluginRef: max-score-picker", 1)
	require.NoError(t, os.WriteFile(configPath, []byte(candidate), 0o600))
	require.Never(t, func() bool { return r.reloadableScheduler.Generation() != 1 }, time.Second, 10*time.Millisecond)
}
