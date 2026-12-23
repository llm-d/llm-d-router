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
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"github.com/go-logr/logr/funcr"
	"github.com/prometheus/client_golang/prometheus"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"sigs.k8s.io/controller-runtime/pkg/log"

	configapiv1 "github.com/llm-d/llm-d-router/apix/config/v1"
	"github.com/llm-d/llm-d-router/pkg/epp/controller"
	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/datastore"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	reqdataprodprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/approximateprefix"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/burstprefix"
	preciseproducer "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/preciseprefixcache"
)

const minimalConfigYAML = `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
  - name: random-picker
    type: random-picker
  - name: single-profile-handler
    type: single-profile-handler
schedulingProfiles:
  - name: default
    plugins:
      - pluginRef: random-picker
`

func TestLoadRawConfig(t *testing.T) {
	ctx := t.Context()

	loaded, err := LoadRawConfig(ctx, &Config{
		ConfigText:   minimalConfigYAML,
		FeatureGates: []string{flowcontrol.FeatureGate},
	})
	require.NoError(t, err)
	require.NotNil(t, loaded.RawConfig)
	require.NotNil(t, loaded.StartupSourceConfig)
	assert.Equal(t, []byte(minimalConfigYAML), loaded.StartupConfigBytes)
	assert.True(t, loaded.FeatureGates[flowcontrol.FeatureGate])
	assert.True(t, loaded.FeatureGates[controller.HAPopulateNonLeaderDatastoreFeatureGate])
	assert.NotSame(t, loaded.RawConfig, loaded.StartupSourceConfig)

	cfgPath := filepath.Join(t.TempDir(), "config.yaml")
	require.NoError(t, os.WriteFile(cfgPath, []byte(minimalConfigYAML), 0o644))
	fromFile, err := LoadRawConfig(ctx, &Config{ConfigFile: cfgPath})
	require.NoError(t, err)
	assert.Equal(t, []byte(minimalConfigYAML), fromFile.StartupConfigBytes)
	assert.False(t, fromFile.FeatureGates[flowcontrol.FeatureGate])

	t.Setenv("EPP_STARTUP_CONFIG_REVISION", "from-env")
	synctest.Test(t, func(t *testing.T) {
		ctx, cancel := context.WithTimeout(t.Context(), time.Second)
		defer cancel()
		cfg := &Config{ConfigFile: cfgPath, WatchConfigFile: true}
		_, err := LoadRawConfig(ctx, cfg)
		require.NoError(t, err)
		_, err = LoadRawConfigForValidation(ctx, cfg)
		require.NoError(t, err)
	})

	_, err = LoadRawConfig(ctx, &Config{ConfigFile: filepath.Join(t.TempDir(), "missing.yaml")})
	require.ErrorIs(t, err, os.ErrNotExist)

	oversizedPath := filepath.Join(t.TempDir(), "oversized.yaml")
	oversized := minimalConfigYAML + "#" + strings.Repeat("x", 1<<20)
	require.NoError(t, os.WriteFile(oversizedPath, []byte(oversized), 0o644))
	_, err = LoadRawConfig(ctx, &Config{ConfigFile: oversizedPath, WatchConfigFile: true})
	require.ErrorContains(t, err, "exceeds 1 MiB limit")

	_, err = LoadRawConfig(ctx, &Config{ConfigFile: cfgPath, ConfigText: minimalConfigYAML})
	require.ErrorContains(t, err, "config-file")
	require.ErrorContains(t, err, "config-text")

	_, err = LoadRawConfig(ctx, &Config{WatchConfigFile: true})
	require.ErrorContains(t, err, "watch-config-file")

	_, err = LoadRawConfig(ctx, &Config{ConfigText: minimalConfigYAML, WatchConfigFile: true})
	require.ErrorContains(t, err, "watch-config-file")
}

func TestConfigStartupWaitsForExpectedRevision(t *testing.T) {
	for _, tc := range []struct {
		name   string
		stale  string
		want   string
		reason string
	}{
		{name: "upgrade", stale: "old", want: "new", reason: "found revision"},
		{name: "missing_file", want: "new", reason: "config file not found"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				ctx, cancel := context.WithCancel(t.Context())
				defer cancel()
				var startupLogs strings.Builder
				ctx = log.IntoContext(ctx, funcr.New(func(_, args string) { fmt.Fprintln(&startupLogs, args) }, funcr.Options{}))
				path := filepath.Join(t.TempDir(), "config.yaml")
				writeConfig := func(revision string) {
					t.Helper()
					configText := startupConfigRevisionPrefix + revision + "\n" +
						strings.Replace(minimalConfigYAML, "name: default", "name: profile-"+revision, 1)
					require.NoError(t, os.WriteFile(path+".new", []byte(configText), 0o600))
					require.NoError(t, os.Rename(path+".new", path))
				}
				if tc.stale != "" {
					writeConfig(tc.stale)
				}
				cfg := &Config{ConfigFile: path, WatchConfigFile: true, StartupConfigRevision: tc.want}
				var loaded *RawConfigResult
				done := make(chan error, 1)
				go func() {
					var err error
					loaded, err = LoadRawConfig(ctx, cfg)
					done <- err
				}()
				synctest.Wait()
				select {
				case err := <-done:
					t.Fatalf("startup returned before the expected revision was projected: %v", err)
				default:
				}
				require.Contains(t, startupLogs.String(), tc.reason)

				writeConfig(tc.want)
				time.Sleep(2 * time.Second)
				synctest.Wait()
				select {
				case err := <-done:
					require.NoError(t, err)
				default:
					t.Fatal("startup did not load the expected revision")
				}
				require.Equal(t, "profile-"+tc.want, loaded.StartupSourceConfig.SchedulingProfiles[0].Name)
			})
		})
	}
}

func TestConfigStartupWaitCancels(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		var startupLogs strings.Builder
		ctx = log.IntoContext(ctx, funcr.New(func(_, args string) { fmt.Fprintln(&startupLogs, args) }, funcr.Options{}))
		cfg := &Config{ConfigFile: filepath.Join(t.TempDir(), "config.yaml"), WatchConfigFile: true, StartupConfigRevision: "expected"}
		done := make(chan error, 1)
		go func() {
			_, err := LoadRawConfig(ctx, cfg)
			done <- err
		}()
		synctest.Wait()
		require.NoError(t, os.WriteFile(cfg.ConfigFile, []byte(startupConfigRevisionPrefix+"stale\n"+minimalConfigYAML), 0o600))
		time.Sleep(2 * time.Second)
		synctest.Wait()
		require.Contains(t, startupLogs.String(), "config file not found")
		require.Equal(t, 1, strings.Count(startupLogs.String(), "found revision"))
		cancel()
		synctest.Wait()
		select {
		case err := <-done:
			require.ErrorIs(t, err, context.Canceled)
			require.ErrorContains(t, err, `found revision "stale"`)
		default:
			t.Fatal("startup did not stop waiting when canceled")
		}
	})
}

func TestConfigStartupWaitFailsOnOversizedFile(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		cfg := &Config{ConfigFile: filepath.Join(t.TempDir(), "config.yaml"), WatchConfigFile: true, StartupConfigRevision: "expected"}
		require.NoError(t, os.WriteFile(cfg.ConfigFile, []byte(minimalConfigYAML), 0o600))
		done := make(chan error, 1)
		go func() {
			_, err := LoadRawConfig(ctx, cfg)
			done <- err
		}()
		synctest.Wait()
		require.NoError(t, os.Truncate(cfg.ConfigFile, (1<<20)+1))
		time.Sleep(2 * time.Second)
		synctest.Wait()
		select {
		case err := <-done:
			require.ErrorContains(t, err, "exceeds 1 MiB limit")
			require.NotContains(t, err.Error(), "no startup revision header")
		default:
			t.Fatal("startup kept waiting after reading an oversized file")
		}
	})
}

func TestConfigStartupValidationAcceptsMatchingRevision(t *testing.T) {
	t.Setenv("EPP_STARTUP_CONFIG_REVISION", "from-env")
	cfg := &Config{ConfigFile: filepath.Join(t.TempDir(), "config.yaml"), WatchConfigFile: true, StartupConfigRevision: "expected"}
	require.NoError(t, os.WriteFile(cfg.ConfigFile, []byte(startupConfigRevisionPrefix+"expected\n"+minimalConfigYAML), 0o600))

	loaded, err := LoadRawConfigForValidation(t.Context(), cfg)
	require.NoError(t, err)
	require.Equal(t, "default", loaded.RawConfig.SchedulingProfiles[0].Name)
}

func TestConfigStartupValidationRejectsMissingFile(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		ctx, cancel := context.WithTimeout(t.Context(), time.Second)
		defer cancel()
		cfg := &Config{ConfigFile: filepath.Join(t.TempDir(), "config.yaml"), WatchConfigFile: true, StartupConfigRevision: "expected"}
		_, err := LoadRawConfigForValidation(ctx, cfg)
		require.ErrorIs(t, err, os.ErrNotExist)
	})
}

func TestConfigStartupValidationRejectsStaleRevision(t *testing.T) {
	for _, tc := range []struct {
		name   string
		header string
		reason string
	}{
		{name: "stale_revision", header: startupConfigRevisionPrefix + "stale\n", reason: `found revision "stale"`},
		{name: "missing_header", reason: "file has no startup revision header"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			path := filepath.Join(t.TempDir(), "config.yaml")
			require.NoError(t, os.WriteFile(path, []byte(tc.header+minimalConfigYAML), 0o600))
			cfg := DefaultConfig()
			cfg.ConfigFile = path
			cfg.WatchConfigFile = true
			cfg.StartupConfigRevision = "expected"
			want := `expected startup config revision "expected", ` + tc.reason
			synctest.Test(t, func(t *testing.T) {
				ctx, cancel := context.WithTimeout(t.Context(), time.Second)
				defer cancel()
				_, err := LoadRawConfigForValidation(ctx, &cfg)
				require.ErrorContains(t, err, want)
				require.ErrorContains(t, ValidateConfig(ctx, cfg), want)
			})
		})
	}
}

func TestLoadRawConfigConcurrent(t *testing.T) {
	ctx := t.Context()
	const workers = 4
	start := make(chan struct{})
	errs := make(chan error, workers)
	var wg sync.WaitGroup
	for range workers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			<-start
			_, err := LoadRawConfig(ctx, &Config{ConfigText: minimalConfigYAML})
			errs <- err
		}()
	}
	close(start)
	wg.Wait()
	close(errs)
	for err := range errs {
		require.NoError(t, err)
	}
}

// TestDefaultPrefixProducer_CountsEveryProducerType fails when an in-tree plugin type that
// loads without parameters and produces PrefixCacheMatchInfo is missing from
// defaultPrefixProducer.
func TestDefaultPrefixProducer_CountsEveryProducerType(t *testing.T) {
	RegisterInTreePlugins()
	precise := configapiv1.PluginSpec{Name: "precise", Type: preciseproducer.PluginType}
	require.Equal(t, "precise", defaultPrefixProducer([]configapiv1.PluginSpec{precise}))

	var producerTypes []string
	key := attrprefix.PrefixCacheMatchInfoDataKey.WithNonEmptyProducerName("other")
	for pluginType, factory := range fwkplugin.Registry {
		handle := fwkplugin.NewEppHandle(t.Context(), nil, fwkplugin.WithMetricsRecorder(prometheus.NewRegistry()))
		p, err := factory("other", fwkplugin.StrictDecoder(nil), handle)
		if err != nil {
			continue
		}
		if producer, ok := p.(fwkplugin.ProducerPlugin); !ok || producer.Produces()[key] == nil {
			continue
		}
		producerTypes = append(producerTypes, pluginType)
		other := configapiv1.PluginSpec{Name: "other", Type: pluginType}
		require.Empty(t, defaultPrefixProducer([]configapiv1.PluginSpec{precise, other}), pluginType)
	}
	require.ElementsMatch(t, []string{
		preciseproducer.PluginType, reqdataprodprefix.ApproxPrefixCachePluginType,
		reqdataprodprefix.MultiClusterPluginType, burstprefix.PluginType,
	}, producerTypes)
}

func TestInstantiateConfig(t *testing.T) {
	ctx := t.Context()

	loaded, err := LoadRawConfig(ctx, &Config{ConfigText: minimalConfigYAML})
	require.NoError(t, err)

	dlRuntime := datalayer.NewRuntime(50 * time.Millisecond)
	ds := datastore.NewDatastore(ctx, dlRuntime)
	extra := &stubDiscovery{name: fwkplugin.TypedName{Type: "test-discovery", Name: "extra-discovery"}}

	cfg, handle, rcCfg, err := InstantiateConfig(ctx, loaded.RawConfig, ds, dlRuntime, 50*time.Millisecond, nil, extra)
	require.NoError(t, err)
	require.NotNil(t, cfg)
	require.NotNil(t, cfg.SchedulerConfig)
	require.NotNil(t, cfg.ParserRegistry)
	require.NotNil(t, handle)
	require.NotNil(t, rcCfg)
	assert.Same(t, extra, handle.Plugin(extra.TypedName().Name))
	assert.NotNil(t, handle.Plugin("random-picker"))
	assert.NotNil(t, handle.Plugin(datalayer.NewPollStatusProducer(nil).TypedName().Name))

	var foundExtra bool
	for _, p := range handle.GetAllPlugins() {
		if p == fwkplugin.Plugin(extra) {
			foundExtra = true
			break
		}
	}
	assert.True(t, foundExtra)

	duplicate := &stubDiscovery{name: fwkplugin.TypedName{Type: "test-discovery", Name: "random-picker"}}
	_, _, _, err = InstantiateConfig(ctx, loaded.RawConfig.DeepCopy(), ds, dlRuntime, 50*time.Millisecond, nil, duplicate)
	require.ErrorContains(t, err, `duplicate plugin name "random-picker"`)
	require.ErrorContains(t, err, "conflicts with built-in plugin")

	pollStatusName := datalayer.NewPollStatusProducer(nil).TypedName().Name
	pollStatusDup := &stubDiscovery{name: fwkplugin.TypedName{Type: "test-discovery", Name: pollStatusName}}
	_, _, _, err = InstantiateConfig(ctx, loaded.RawConfig.DeepCopy(), ds, dlRuntime, 50*time.Millisecond, nil, pollStatusDup)
	require.ErrorContains(t, err, fmt.Sprintf("duplicate plugin name %q", pollStatusName))
	require.ErrorContains(t, err, "conflicts with built-in plugin")

	pickerCollisionYAML := strings.ReplaceAll(minimalConfigYAML, "random-picker", pollStatusName)
	pickerCollisionYAML = strings.Replace(pickerCollisionYAML, "type: "+pollStatusName, "type: random-picker", 1)
	collidingLoaded, err := LoadRawConfig(ctx, &Config{ConfigText: pickerCollisionYAML})
	require.NoError(t, err)
	_, _, _, err = InstantiateConfig(ctx, collidingLoaded.RawConfig, ds, dlRuntime, 50*time.Millisecond, nil, nil)
	require.ErrorContains(t, err, fmt.Sprintf("duplicate plugin name %q", pollStatusName))
	require.ErrorContains(t, err, "conflicts with built-in plugin "+datalayer.NewPollStatusProducer(nil).TypedName().String())
}
