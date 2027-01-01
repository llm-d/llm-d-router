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
	"encoding/json"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/require"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"

	configapiv1 "github.com/llm-d/llm-d-router/apix/config/v1"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
)

const (
	configDebugPath       = "/debug/config"
	configDebugPluginType = "config-debug-test"
	redactedParameters    = `"[REDACTED]"`
)

// configDebugPlugin accepts any parameters, except a "reject" key on reload.
type configDebugPlugin struct {
	name     string
	rejected atomic.Bool
}

func (p *configDebugPlugin) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: configDebugPluginType, Name: p.name}
}

func (p *configDebugPlugin) PrepareReconfigure(parameters *json.Decoder) (func(), error) {
	raw := map[string]json.RawMessage{}
	if err := parameters.Decode(&raw); err != nil {
		return nil, err
	}
	if _, reject := raw["reject"]; reject {
		p.rejected.Store(true)
		return nil, fwkplugin.ErrStartupOnlyParameter
	}
	return func() {}, nil
}

func registerConfigDebugPlugin(t *testing.T) {
	t.Helper()
	fwkplugin.Register(configDebugPluginType, fwkplugin.StabilityStable, func(name string, _ *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
		return &configDebugPlugin{name: name}, nil
	})
	t.Cleanup(func() {
		delete(fwkplugin.Registry, configDebugPluginType)
		delete(fwkplugin.RegistryMetadata, configDebugPluginType)
	})
}

// newConfigDebugFile writes a watched config file that holds the plugins
// "subject" and "proxied". The returned function rewrites the parameters of
// "subject" and the picker of the scheduling profile.
func newConfigDebugFile(t *testing.T, parameters string) (Config, func(parameters, picker string)) {
	t.Helper()
	registerConfigDebugPlugin(t)
	dir := t.TempDir()
	endpointsPath := filepath.Join(dir, "endpoints.yaml")
	require.NoError(t, os.WriteFile(endpointsPath, []byte("endpoints: []\n"), 0o600))
	cfgPath := filepath.Join(dir, "config.yaml")
	write := func(parameters, picker string) {
		text := strings.Replace(fileDiscoveryConfigYAML(endpointsPath), "plugins:\n",
			"plugins:\n  - name: other-picker\n    type: random-picker\n  - name: rejected-picker\n    type: random-picker\n"+
				"  - name: subject\n    type: "+configDebugPluginType+"\n    parameters: "+parameters+"\n"+
				"  - name: proxied\n    type: metrics-data-source\n    parameters: {\"proxyURL\":\"http://user:s3cr3t@proxy:3128\"}\n", 1)
		text = strings.Replace(text, "pluginRef: random-picker", "pluginRef: "+picker, 1)
		// Written in place: on macOS, a rename while the watch is being set up
		// can leave the watcher with only its 30-second poll.
		require.NoError(t, os.WriteFile(cfgPath, []byte(text), 0o600))
	}
	write(parameters, "random-picker")
	return testConfig(func(c *Config) {
		c.ConfigFile = cfgPath
		c.WatchConfigFile = true
	}), write
}

// newConfigDebugEngine builds an engine from newConfigDebugFile.
func newConfigDebugEngine(t *testing.T, parameters string) (*Engine, func(parameters, picker string)) {
	t.Helper()
	cfg, write := newConfigDebugFile(t, parameters)
	eng, err := New(t.Context(), cfg, WithLogger(logr.Discard()))
	require.NoError(t, err)
	return eng, write
}

// newRawConfigDebugEngine builds an engine from a parsed configuration changed
// by mutate, which can set values that a configuration file cannot hold.
func newRawConfigDebugEngine(t *testing.T, mutate func(*configapiv1.EndpointPickerConfig)) *Engine {
	t.Helper()
	registerConfigDebugPlugin(t)
	path := filepath.Join(t.TempDir(), "endpoints.yaml")
	require.NoError(t, os.WriteFile(path, []byte("endpoints: []\n"), 0o600))
	cfg := testConfig(func(c *Config) { c.ConfigText = fileDiscoveryConfigYAML(path) })
	loaded, err := LoadRawConfig(t.Context(), &cfg)
	require.NoError(t, err)
	mutate(loaded.RawConfig)
	eng, err := New(t.Context(), cfg, WithRawConfig(loaded), WithLogger(logr.Discard()))
	require.NoError(t, err)
	return eng
}

func getConfig(handler http.Handler) *httptest.ResponseRecorder {
	rec := httptest.NewRecorder()
	handler.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, configDebugPath, nil))
	return rec
}

// decodePlugins returns the parameters of each served plugin by name.
func decodePlugins(t *testing.T, body []byte) map[string]string {
	t.Helper()
	var got struct {
		Timestamp time.Time `json:"timestamp"`
		Config    struct {
			Plugins []struct {
				Name       string          `json:"name"`
				Parameters json.RawMessage `json:"parameters"`
			} `json:"plugins"`
		} `json:"config"`
	}
	require.NoError(t, json.Unmarshal(body, &got))
	require.False(t, got.Timestamp.IsZero())
	plugins := make(map[string]string, len(got.Config.Plugins))
	for _, p := range got.Config.Plugins {
		plugins[p.Name] = string(p.Parameters)
	}
	return plugins
}

func TestConfigDebug_HidesParameters(t *testing.T) {
	const secret, number = "s3cr3t", "73313"
	tests := []struct {
		name       string
		parameters string
		leak       string // Empty when the parameters hold no secret.
	}{
		{"string", `{"password":"s3cr3t"}`, secret},
		{"number", `{"password":73313}`, number},
		{"list", `{"headers":[{"name":"X-Api-Key","value":"s3cr3t"}]}`, secret},
		{"nested_map", `{"indexerConfig":{"kvBlockIndexConfig":{"redisConfig":{"address":"redis://user:s3cr3t@host:6379/0"}}}}`, secret},
		{"secret_as_key", `{"tokens":{"s3cr3t":5}}`, secret},
		{"empty", `{}`, ""},
		{"null", `null`, ""},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			eng, _ := newConfigDebugEngine(t, tt.parameters)
			handler := eng.ConfigDebugHandler()
			require.NotNil(t, handler)
			rec := getConfig(handler)
			require.Equal(t, http.StatusOK, rec.Code)
			require.Equal(t, "application/json", rec.Header().Get("Content-Type"))
			if tt.leak != "" {
				// The timestamp can contain the digits of a numeric leak.
				var got struct {
					Config json.RawMessage `json:"config"`
				}
				require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &got))
				require.NotContains(t, string(got.Config), tt.leak)
			}
			plugins := decodePlugins(t, rec.Body.Bytes())
			require.Contains(t, plugins, "subject")
			require.Contains(t, plugins, "proxied")
			for name, parameters := range plugins {
				require.Equal(t, redactedParameters, parameters, name)
			}
		})
	}
}

func TestConfigDebug_HidesUnencodableParameters(t *testing.T) {
	eng := newRawConfigDebugEngine(t, func(cfg *configapiv1.EndpointPickerConfig) {
		cfg.Plugins = append(cfg.Plugins,
			configapiv1.PluginSpec{Name: "invalid", Type: configDebugPluginType, Parameters: json.RawMessage(`{"password":"s3cr3t"`)},
			configapiv1.PluginSpec{Name: "empty", Type: configDebugPluginType, Parameters: json.RawMessage{}})
	})
	handler := eng.ConfigDebugHandler()
	require.NotNil(t, handler)
	body := getConfig(handler).Body
	require.NotContains(t, body.String(), "s3cr3t")
	require.Contains(t, body.String(), `"pluginRef":"random-picker"`)
	plugins := decodePlugins(t, body.Bytes())
	require.Equal(t, redactedParameters, plugins["invalid"])
	require.Equal(t, redactedParameters, plugins["empty"])
}

func TestConfigDebug_FailsWhenConfigCannotBeEncoded(t *testing.T) {
	eng := newRawConfigDebugEngine(t, func(cfg *configapiv1.EndpointPickerConfig) {
		weight := math.NaN()
		cfg.SchedulingProfiles[0].Plugins[0].Weight = &weight
	})
	handler := eng.ConfigDebugHandler()
	require.NotNil(t, handler)
	rec := getConfig(handler)
	require.Equal(t, http.StatusInternalServerError, rec.Code)
	require.Equal(t, "failed to encode configuration\n", rec.Body.String())
}

func TestConfigDebug_TrustedCallerAuth(t *testing.T) {
	secret := strings.Repeat("s3cr3t", 6)
	t.Setenv("CALLER_SECRET", secret)
	secretFile := filepath.Join(t.TempDir(), "caller?sig=path-marker")
	require.NoError(t, os.WriteFile(secretFile, []byte(secret), 0o600))
	skew := &metav1.Duration{Duration: 30 * time.Second}
	tests := []struct {
		name string
		auth configapiv1.TrustedCallerAuthConfig
		want string
	}{
		{"secret_file", configapiv1.TrustedCallerAuthConfig{SecretFile: secretFile, MaxClockSkew: skew}, `{"secretFile":"[REDACTED]","maxClockSkew":"30s"}`},
		{"secret_env", configapiv1.TrustedCallerAuthConfig{SecretEnv: "CALLER_SECRET", MaxClockSkew: skew}, `{"secretEnv":"CALLER_SECRET","maxClockSkew":"30s"}`},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var caller, before *configapiv1.EndpointPickerConfig
			eng := newRawConfigDebugEngine(t, func(cfg *configapiv1.EndpointPickerConfig) {
				cfg.RequestHandler = &configapiv1.RequestHandlerConfig{TrustedCallerAuth: &tt.auth}
				caller, before = cfg, cfg.DeepCopy()
			})
			require.Equal(t, before.RequestHandler.TrustedCallerAuth, caller.RequestHandler.TrustedCallerAuth)
			// Defaulting can add plugins to the caller's configuration.
			require.Subset(t, caller.Plugins, before.Plugins)
			handler := eng.ConfigDebugHandler()
			require.NotNil(t, handler)
			body := getConfig(handler).Body.String()
			require.NotContains(t, body, "path-marker")
			require.NotContains(t, body, "s3cr3t")
			require.Contains(t, body, `"trustedCallerAuth":`+tt.want)
		})
	}
}

func TestConfigDebug_NotInAdminHandlers(t *testing.T) {
	eng, _ := newConfigDebugEngine(t, `{}`)
	require.NotContains(t, eng.AdminHandlers(), configDebugPath)
	require.NotNil(t, eng.ConfigDebugHandler())
}

func TestConfigDebug_IgnoresCallerChangesAfterNew(t *testing.T) {
	const changed = "renamed-by-caller"
	cfg, write := newConfigDebugFile(t, `{}`)
	loaded, err := LoadRawConfig(t.Context(), &cfg)
	require.NoError(t, err)
	eng, err := New(t.Context(), cfg, WithRawConfig(loaded), WithLogger(logr.Discard()))
	require.NoError(t, err)
	handler := eng.ConfigDebugHandler()
	require.NotNil(t, handler)

	renamed := false
	for i := range loaded.RawConfig.Plugins {
		if loaded.RawConfig.Plugins[i].Name == "subject" {
			loaded.RawConfig.Plugins[i].Name = changed
			renamed = true
		}
	}
	require.True(t, renamed)

	ctx, cancel := context.WithCancel(t.Context())
	engineDone := make(chan error, 1)
	go func() { engineDone <- eng.Start(ctx) }()
	t.Cleanup(func() {
		cancel()
		require.NoError(t, <-engineDone)
	})
	write(`{}`, "other-picker")
	require.Eventually(t, func() bool {
		return strings.Contains(getConfig(handler).Body.String(), `"pluginRef":"other-picker"`)
	}, 5*time.Second, 10*time.Millisecond)
	require.NotContains(t, getConfig(handler).Body.String(), changed)
}

func TestConfigDebug_RejectsOtherMethods(t *testing.T) {
	eng, _ := newConfigDebugEngine(t, `{}`)
	handler := eng.ConfigDebugHandler()
	require.NotNil(t, handler)
	for _, method := range []string{http.MethodPost, http.MethodDelete, http.MethodHead} {
		t.Run(method, func(t *testing.T) {
			rec := httptest.NewRecorder()
			handler.ServeHTTP(rec, httptest.NewRequest(method, configDebugPath, nil))
			require.Equal(t, http.StatusMethodNotAllowed, rec.Code)
			require.Equal(t, http.MethodGet, rec.Header().Get("Allow"))
		})
	}
}

func TestConfigDebug_FollowsReloads(t *testing.T) {
	const reloaded, rejected = `"pluginRef":"other-picker"`, `"pluginRef":"rejected-picker"`
	eng, write := newConfigDebugEngine(t, `{"level":1,"password":"s3cr3t"}`)
	handler := eng.ConfigDebugHandler()
	require.NotNil(t, handler)
	startup := getConfig(handler).Body
	require.NotContains(t, startup.String(), reloaded)

	ctx, cancel := context.WithCancel(t.Context())
	engineDone, leaked := make(chan error, 1), make(chan bool, 1)
	go func() { engineDone <- eng.Start(ctx) }()
	go func() {
		found := false
		for ctx.Err() == nil {
			body := getConfig(handler).Body.String()
			found = found || strings.Contains(body, "s3cr3t") || strings.Contains(body, rejected)
		}
		leaked <- found
	}()
	t.Cleanup(func() {
		cancel()
		require.NoError(t, <-engineDone)
		require.False(t, <-leaked, "a response held a secret or a rejected configuration")
	})

	write(`{"level":2,"password":"s3cr3t"}`, "other-picker")
	require.Eventually(t, func() bool {
		return strings.Contains(getConfig(handler).Body.String(), reloaded)
	}, 5*time.Second, 10*time.Millisecond)
	require.NotContains(t, getConfig(handler).Body.String(), `"pluginRef":"random-picker"`)
	// Plugins added by defaulting stay listed.
	require.Equal(t, decodePlugins(t, startup.Bytes()), decodePlugins(t, getConfig(handler).Body.Bytes()))

	subject, ok := eng.PluginHandle().Plugin("subject").(*configDebugPlugin)
	require.True(t, ok)
	write(`{"level":3,"password":"s3cr3t","reject":true}`, "rejected-picker")
	require.Eventually(t, subject.rejected.Load, 5*time.Second, 10*time.Millisecond)
	require.Contains(t, getConfig(handler).Body.String(), reloaded)

	// Reloads run in order, so once this one is served the rejected one is over.
	write(`{"level":4,"password":"s3cr3t"}`, "random-picker")
	require.Eventually(t, func() bool {
		return strings.Contains(getConfig(handler).Body.String(), `"pluginRef":"random-picker"`)
	}, 5*time.Second, 10*time.Millisecond)
}
