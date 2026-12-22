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

package main

import (
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/go-logr/logr"
	"github.com/prometheus/client_golang/prometheus"

	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	coordmetrics "github.com/llm-d/llm-d-router/pkg/coordinator/metrics"
	"github.com/llm-d/llm-d-router/pkg/coordinator/metrics/metricstest"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline/builder"
	"github.com/llm-d/llm-d-router/pkg/coordinator/steps/eppsplit"
)

const watchConfigTemplate = `gateway:
  address: http://gw
pipeline:
  worker_format: passthrough
  steps:
    - type: epp-split
      params:
        percent: {canary: %d}
    - type: decode
`

func reloadsBy(t *testing.T, reg *prometheus.Registry, result string) float64 {
	t.Helper()
	families, err := reg.Gather()
	if err != nil {
		t.Fatal(err)
	}
	for _, f := range families {
		if f.GetName() != "llm_d_coordinator_config_reload_total" {
			continue
		}
		for _, m := range f.GetMetric() {
			for _, l := range m.GetLabel() {
				if l.GetName() == "result" && l.GetValue() == result {
					return m.GetCounter().GetValue()
				}
			}
		}
	}
	return 0
}

// Editing coordinator.yaml changes the epp-split split live; an invalid edit
// keeps the running split.
func TestWatchConfigReloadsStepParams(t *testing.T) {
	reg := metricstest.NewRegistry(t, coordmetrics.Register, coordmetrics.Reset)
	path := filepath.Join(t.TempDir(), "coordinator.yaml")
	write := func(content string) {
		t.Helper()
		if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	write(fmt.Sprintf(watchConfigTemplate, 0))
	initial, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	cfg, err := config.Load(path)
	if err != nil {
		t.Fatal(err)
	}
	loaded := *cfg
	p, err := builder.Build(cfg, gateway.New(cfg.Gateway))
	if err != nil {
		t.Fatal(err)
	}
	go watchConfig(t.Context(), logr.Discard(), path, 5*time.Millisecond, initial, &loaded, p)
	version := func() string {
		reqCtx := &pipeline.RequestContext{OriginalHeaders: http.Header{}}
		if err := p.Steps()[0].Execute(t.Context(), reqCtx); err != nil {
			t.Fatal(err)
		}
		return reqCtx.OriginalHeaders.Get(eppsplit.DefaultHeader)
	}
	waitFor := func(result string, n float64) {
		t.Helper()
		for deadline := time.Now().Add(5 * time.Second); reloadsBy(t, reg, result) < n; time.Sleep(5 * time.Millisecond) {
			if time.Now().After(deadline) {
				t.Fatalf("no %s reload", result)
			}
		}
	}

	write(fmt.Sprintf(watchConfigTemplate, 100))
	waitFor(coordmetrics.ConfigReloadSuccess, 1)
	if got := version(); got != "canary" {
		t.Fatalf("version = %q after the edit, want canary", got)
	}
	write(fmt.Sprintf(watchConfigTemplate, 150))
	waitFor(coordmetrics.ConfigReloadInvalid, 1)
	if got := version(); got != "canary" {
		t.Fatalf("version = %q after an invalid edit, want canary", got)
	}
}
