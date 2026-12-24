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

package profiling

import (
	"runtime"
	"testing"
)

func TestPprofHandlersKeepsMutexProfileFraction(t *testing.T) {
	previous := runtime.SetMutexProfileFraction(5)
	t.Cleanup(func() { runtime.SetMutexProfileFraction(previous) })

	if _, ok := PprofHandlers()["/debug/pprof/mutex"]; !ok {
		t.Error("PprofHandlers() does not serve /debug/pprof/mutex")
	}
	if got := runtime.SetMutexProfileFraction(-1); got != 5 {
		t.Errorf("mutex profile fraction after PprofHandlers() = %d, want 5", got)
	}
}
