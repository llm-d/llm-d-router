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
	"os/exec"
	"strings"
	"testing"
)

func TestCoordinatorDoesNotImportEPP(t *testing.T) {
	trackSources(t)
	cmd := exec.CommandContext(t.Context(), "go", "list", "-json", "./pkg/coordinator/...")
	cmd.Dir = "../../.."
	out, err := cmd.Output()
	if err != nil {
		t.Fatal(err)
	}
	dec := json.NewDecoder(bytes.NewReader(out))
	for dec.More() {
		var pkg struct {
			ImportPath string
			Deps       []string
		}
		if err := dec.Decode(&pkg); err != nil {
			t.Fatal(err)
		}
		for _, dep := range pkg.Deps {
			// asyncbroker uses the six metadata headers. Moving them to
			// pkg/common/request belongs in a separate cleanup.
			if dep == modulePath+"/pkg/epp/metadata" {
				continue
			}
			if strings.HasPrefix(dep+"/", modulePath+"/pkg/epp/") {
				t.Errorf("%s depends on %s", pkg.ImportPath, dep)
			}
		}
	}
}
