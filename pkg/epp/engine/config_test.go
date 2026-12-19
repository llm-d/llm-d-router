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
	"bytes"
	"os"
	"os/exec"
	"strings"
	"testing"
)

func TestTransportNeutralDependencies(t *testing.T) {
	forbidden := []string{
		"github.com/spf13/pflag",
		"github.com/envoyproxy/go-control-plane",
		"github.com/llm-d/llm-d-router/pkg/epp/handlers",
		"github.com/llm-d/llm-d-router/pkg/epp/server",
		"google.golang.org/grpc",
	}

	var stderr bytes.Buffer
	cmd := exec.CommandContext(t.Context(), "go", "list", "-f", `{{join .Deps "\n"}}`, ".")
	cmd.Env = append(os.Environ(), "CGO_ENABLED=0", "GOOS=linux", "GOARCH=amd64")
	cmd.Stderr = &stderr
	out, err := cmd.Output()
	if err != nil {
		t.Fatalf("go list: %v\n%s", err, stderr.String())
	}

	for dep := range strings.Lines(string(out)) {
		dep = strings.TrimSpace(dep)
		for _, prefix := range forbidden {
			if dep == prefix || strings.HasPrefix(dep, prefix+"/") {
				t.Errorf("pkg/epp/engine depends on forbidden transport or CLI package %q", dep)
			}
		}
	}
}
