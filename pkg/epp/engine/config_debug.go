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
	"net/http"
	"time"

	configapiv1 "github.com/llm-d/llm-d-router/apix/config/v1"
)

// ConfigDebugPath is where a host serves Engine.ConfigDebugHandler.
const ConfigDebugPath = "/debug/config"

const redactedValue = "[REDACTED]"

type configDebugResponse struct {
	Timestamp string          `json:"timestamp"`
	Config    json.RawMessage `json:"config"`
}

// ConfigDebugHandler returns the handler for ConfigDebugPath, or nil when the
// engine holds no configuration. The caller must serve it at ConfigDebugPath
// only behind authentication and authorization, because the response describes
// the configuration of the deployment.
func (e *Engine) ConfigDebugHandler() http.Handler {
	if e.configSnapshot.Load() == nil {
		return nil
	}
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet {
			w.Header().Set("Allow", http.MethodGet)
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}
		config := *e.configSnapshot.Load()
		payload, err := json.Marshal(configDebugResponse{
			Timestamp: nowFunc().UTC().Format(time.RFC3339Nano),
			Config:    config,
		})
		if err != nil || config == nil {
			http.Error(w, "failed to encode configuration", http.StatusInternalServerError)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write(payload)
	})
}

// publishConfig redacts cfg and makes it the configuration ConfigDebugPath serves.
func (e *Engine) publishConfig(cfg *configapiv1.EndpointPickerConfig) {
	snapshot := redactConfig(cfg)
	e.configSnapshot.Store(&snapshot)
}

// publishReloadedConfig publishes the startup configuration with the scheduling
// profiles of applied. A reload can otherwise change only plugin parameters,
// which are never shown. The startup configuration also lists the plugins added
// by defaulting.
func (e *Engine) publishReloadedConfig(applied *configapiv1.EndpointPickerConfig) {
	cfg := *e.rawConfig
	cfg.SchedulingProfiles = applied.SchedulingProfiles
	e.publishConfig(&cfg)
}

// redactConfig encodes cfg without plugin parameters and the caller secret path.
// Parameters are free-form JSON, so no rule can tell which values are secret.
// It returns nil when cfg cannot be encoded.
func redactConfig(cfg *configapiv1.EndpointPickerConfig) json.RawMessage {
	placeholder := json.RawMessage(`"` + redactedValue + `"`)
	cfg = cfg.DeepCopy()
	for i := range cfg.Plugins {
		cfg.Plugins[i].Parameters = placeholder
	}
	if rh := cfg.RequestHandler; rh != nil && rh.TrustedCallerAuth != nil && rh.TrustedCallerAuth.SecretFile != "" {
		rh.TrustedCallerAuth.SecretFile = redactedValue
	}
	data, err := json.Marshal(cfg)
	if err != nil {
		return nil
	}
	return data
}
