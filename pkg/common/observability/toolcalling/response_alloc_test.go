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

package toolcalling

import (
	"strings"
	"testing"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
)

func TestResponseDetectorAllocationCeiling(t *testing.T) {
	// Walking the metadata decodes each escaped key.
	body := []byte(`{"metadata":{` + strings.Repeat(`"\u0070ad":"value",`, 127) + `"last":"value"},"choices":[{"message":{"tool_calls":[null]}}]}`)
	allocations := testing.AllocsPerRun(100, func() {
		detector, err := NewResponseDetector(reqcommon.APITypeChatCompletions, false)
		if err != nil || !detector.Observe(body, true) || detector.DetectionIncomplete() {
			t.Fatal("expected a complete tool-call detection")
		}
	})
	t.Logf("allocations per response: %.0f", allocations)
	if allocations > 30 {
		t.Fatalf("got %.0f allocations per response, want at most 30", allocations)
	}
}
