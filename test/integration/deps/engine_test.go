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

package deps

import (
	"bytes"
	"encoding/json"
	"os"
	"os/exec"
	"strings"
	"testing"
)

// TestEngineTransportNeutralDependencies checks that pkg/epp/engine does not
// transitively depend on pkg/epp/handlers or pkg/epp/server (Envoy is already
// guarded by TestEnvoyDependencyBoundary), and does not directly import CLI
// flag parsing or gRPC transport packages.
func TestEngineTransportNeutralDependencies(t *testing.T) {
	trackSources(t)

	forbiddenTransitive := []string{
		modulePath + "/pkg/epp/handlers",
		modulePath + "/pkg/epp/server",
	}
	// pflag and google.golang.org/grpc enter transitively through requestcontrol
	// (logging, client-go, component-base/metrics, and otel); guard direct imports
	// and allow only google.golang.org/grpc/codes for status-code values.
	forbiddenDirect := []string{
		"github.com/spf13/pflag",
		"google.golang.org/grpc",
	}

	var stderr bytes.Buffer
	cmd := exec.CommandContext(t.Context(), "go", "list", "-json", modulePath+"/pkg/epp/engine")
	cmd.Env = append(os.Environ(), "CGO_ENABLED=0", "GOOS=linux", "GOARCH=amd64")
	cmd.Stderr = &stderr
	out, err := cmd.Output()
	if err != nil {
		t.Fatalf("go list: %v\n%s", err, stderr.String())
	}

	var pkg struct {
		Imports []string
		Deps    []string
	}
	if err := json.Unmarshal(out, &pkg); err != nil {
		t.Fatalf("unmarshal go list: %v", err)
	}

	for _, dep := range pkg.Deps {
		for _, prefix := range forbiddenTransitive {
			if dep == prefix || strings.HasPrefix(dep, prefix+"/") {
				t.Errorf("pkg/epp/engine transitively depends on forbidden package %q", dep)
			}
		}
	}
	for _, imp := range pkg.Imports {
		if imp == "google.golang.org/grpc/codes" {
			continue
		}
		for _, prefix := range forbiddenDirect {
			if imp == prefix || strings.HasPrefix(imp, prefix+"/") {
				t.Errorf("pkg/epp/engine directly imports forbidden transport or CLI package %q", imp)
			}
		}
	}
}
