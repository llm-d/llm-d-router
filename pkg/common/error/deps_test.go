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

package error

import (
	"os/exec"
	"strings"
	"testing"
)

// envoyModule is the module that holds the Envoy ext_proc protobuf types.
const envoyModule = "github.com/envoyproxy/go-control-plane"

// TestNoEnvoyDependency keeps this package usable by callers that do not speak
// ext_proc. Schedulers, flow control and plugins import it for the Error type,
// so an Envoy import here reaches all of them.
func TestNoEnvoyDependency(t *testing.T) {
	out, err := exec.CommandContext(t.Context(), "go", "list", "-deps", ".").Output()
	if err != nil {
		t.Fatalf("go list -deps: %v", err)
	}
	for dep := range strings.Lines(string(out)) {
		if strings.HasPrefix(dep, envoyModule) {
			t.Errorf("package depends on %s", strings.TrimSpace(dep))
		}
	}
}
