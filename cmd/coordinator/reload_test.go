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
	"testing"

	"github.com/go-logr/logr"

	"github.com/llm-d/llm-d-router/pkg/common/filewatch"
	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline/builder"
)

// reloadConfigFile is a coordinator.yaml with the given epp-split percent.
func reloadConfigFile(percent string) []byte {
	return fmt.Appendf(nil, `gateway:
  address: http://gw
pipeline:
  worker_format: passthrough
  steps:
    - type: epp-split
      params:
        percent: %s
    - type: decode
`, percent)
}

// Each changed file content applies the epp-split params it states, or keeps
// the running split.
func TestConfigReload(t *testing.T) {
	const path = "coordinator.yaml"
	startup, err := config.LoadBytes(path, reloadConfigFile("{canary: 0}"))
	if err != nil {
		t.Fatal(err)
	}
	p, err := builder.Build(startup, gateway.New(startup.Gateway))
	if err != nil {
		t.Fatal(err)
	}
	startupCfg := *startup
	reload := configReload(logr.Discard(), path, &startupCfg, p)
	version := func() string {
		reqCtx := &pipeline.RequestContext{OriginalHeaders: http.Header{}}
		if err := p.Steps()[0].Execute(t.Context(), reqCtx); err != nil {
			t.Fatal(err)
		}
		return reqCtx.EPPVersion
	}
	for _, step := range []struct {
		name    string
		attempt filewatch.FileAttempt
		want    string
	}{
		{"ramp", filewatch.FileAttempt{Content: reloadConfigFile("{canary: 100}")}, "canary"},
		// Applied, it would send everyone to stable.
		{"invalid", filewatch.FileAttempt{Content: reloadConfigFile("{canary: 0, other: 150}")}, "canary"},
	} {
		reload(step.attempt)
		if got := version(); got != step.want {
			t.Fatalf("%s: version = %q, want %q", step.name, got, step.want)
		}
	}
}
