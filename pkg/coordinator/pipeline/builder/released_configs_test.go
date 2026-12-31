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

package builder

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/alicebob/miniredis/v2"

	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
)

// TestReleasedConfigs loads the configs of every supported release. A key that
// nothing reads is an error, so the test fails when a release's key goes away
// without a shim.
func TestReleasedConfigs(t *testing.T) {
	// Together, the files of a minor release have every key that it accepts.
	const releasedConfigsGlob = "../../../../test/testdata/coordinator/v*.yaml"

	files, err := filepath.Glob(releasedConfigsGlob)
	if err != nil || len(files) == 0 {
		t.Fatalf("no configs found at %s (error %v)", releasedConfigsGlob, err)
	}
	for _, file := range files {
		name := strings.ReplaceAll(strings.TrimSuffix(filepath.Base(file), ".yaml"), ".", "_")
		t.Run(name, func(t *testing.T) {
			text, err := os.ReadFile(file)
			if err != nil {
				t.Fatal(err)
			}
			// The async-broker step connects to Redis when it is built.
			cfg := loadYAML(t, strings.ReplaceAll(string(text), "redis:6379", miniredis.RunT(t).Addr()))
			if _, err := Build(cfg, gateway.New(cfg.Gateway)); err != nil {
				t.Fatalf("Build() unexpected error: %v", err)
			}
		})
	}
}
