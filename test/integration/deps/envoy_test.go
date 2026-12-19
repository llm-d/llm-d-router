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

// Package deps holds tests of the module's package dependency graph.
package deps

import (
	"bytes"
	"encoding/json"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

const (
	// modulePath is the import path of this module.
	modulePath = "github.com/llm-d/llm-d-router"
	// envoyModule is the module that holds the Envoy ext_proc protobuf types.
	envoyModule = "github.com/envoyproxy/go-control-plane"
	// moduleRoot is the module's root directory, relative to this package.
	moduleRoot = "../../.."
)

// envoyDependents are the packages under pkg/ and cmd/ that depend on Envoy,
// directly or through another package. Only the ext_proc transport belongs
// here. Schedulers, flow control, plugins and the coordinator are usable by
// callers that do not speak ext_proc, so a new entry needs a reason.
var envoyDependents = []string{
	"cmd/epp",
	"cmd/epp/runner",
	"pkg/common/envoy",
	"pkg/epp/handlers",
	"pkg/epp/server",
}

// trackSources reads the status of go.mod, go.sum and every Go file in the
// module. go test reuses a cached result while the files that the test process
// read are unchanged, and it does not see what the go list subprocess reads.
// Without this, a cached pass would hide a new dependency.
func trackSources(t *testing.T) {
	t.Helper()
	for _, name := range []string{"go.mod", "go.sum"} {
		if _, err := os.Stat(filepath.Join(moduleRoot, name)); err != nil {
			t.Fatalf("module root: %v", err)
		}
	}
	err := filepath.WalkDir(moduleRoot, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		name := d.Name()
		if d.IsDir() {
			// The go tool ignores these directories too.
			if path != moduleRoot && (strings.HasPrefix(name, ".") || strings.HasPrefix(name, "_") || name == "testdata") {
				return filepath.SkipDir
			}
			return nil
		}
		if strings.HasSuffix(name, ".go") {
			_, err = os.Stat(path)
		}
		return err
	})
	if err != nil {
		t.Fatalf("walk module: %v", err)
	}
}

// TestEnvoyDependencyBoundary checks the non-test dependencies of every package
// under pkg/ and cmd/ against envoyDependents.
func TestEnvoyDependencyBoundary(t *testing.T) {
	trackSources(t)

	var stderr bytes.Buffer
	cmd := exec.CommandContext(t.Context(), "go", "list", "-f", `{{.ImportPath}} {{join .Deps " "}}`,
		modulePath+"/pkg/...", modulePath+"/cmd/...")
	// The binaries ship for Linux, so the result must not follow the host platform.
	cmd.Env = append(os.Environ(), "CGO_ENABLED=0", "GOOS=linux", "GOARCH=amd64")
	cmd.Stderr = &stderr
	out, err := cmd.Output()
	if err != nil {
		t.Fatalf("go list: %v\n%s", err, stderr.String())
	}

	var listed []string
	for line := range strings.Lines(string(out)) {
		fields := strings.Fields(line)
		if len(fields) == 0 {
			continue
		}
		pkg := strings.TrimPrefix(fields[0], modulePath+"/")
		listed = append(listed, pkg)
		depends := slices.ContainsFunc(fields[1:], func(dep string) bool {
			return strings.HasPrefix(dep, envoyModule)
		})
		allowed := slices.Contains(envoyDependents, pkg)
		switch {
		case depends && !allowed:
			t.Errorf("%s depends on %s; only the ext_proc transport may", pkg, envoyModule)
		case !depends && allowed:
			t.Errorf("%s no longer depends on %s; remove it from envoyDependents", pkg, envoyModule)
		}
	}
	if len(listed) == 0 {
		t.Fatal("go list returned no packages")
	}
	for _, pkg := range envoyDependents {
		if !slices.Contains(listed, pkg) {
			t.Errorf("%s is in envoyDependents but is not a package under pkg/ or cmd/; remove it", pkg)
		}
	}
}

// TestEngineTransportNeutralDependencies checks that pkg/epp/engine does not
// transitively depend on Envoy, pkg/epp/handlers, or pkg/epp/server, and does
// not directly import CLI flag parsing or gRPC transport packages.
func TestEngineTransportNeutralDependencies(t *testing.T) {
	trackSources(t)

	forbiddenTransitive := []string{
		envoyModule,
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
