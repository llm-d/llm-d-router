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
	"flag"
	"fmt"
	"runtime"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/epp/engine"
)

// TestPprofProfileRates sets process-wide profile rates, so it must not run in
// parallel with other tests.
func TestPprofProfileRates(t *testing.T) {
	if flag.Lookup("test.blockprofile").Value.String() != "" {
		t.Skip("changes the block profile rate that -blockprofile needs")
	}
	manager := func(t *testing.T, enabled bool) {
		_, err := buildManager(t, fmt.Sprintf("  enable_pprof: %t\n", enabled))
		require.NoError(t, err)
	}
	fileDiscovery := func(_ *testing.T, enabled bool) {
		cfg := &routerConfig{}
		cfg.server.EnablePprof = enabled
		fileModeMetricsMux(cfg, engine.NewWithDependencies(engine.Dependencies{}))
	}

	tests := []struct {
		name              string
		start             func(*testing.T, bool)
		enabled           bool
		wantMutexFraction int
	}{
		{name: "manager_pprof_enabled", start: manager, enabled: true, wantMutexFraction: 1},
		{name: "manager_pprof_disabled", start: manager},
		{name: "file_discovery_pprof_enabled", start: fileDiscovery, enabled: true, wantMutexFraction: 1},
		{name: "file_discovery_pprof_disabled", start: fileDiscovery},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			previous := runtime.SetMutexProfileFraction(0)
			runtime.SetBlockProfileRate(0)
			t.Cleanup(func() {
				runtime.SetMutexProfileFraction(previous)
				runtime.SetBlockProfileRate(0)
			})

			tt.start(t, tt.enabled)

			require.Equal(t, tt.wantMutexFraction, runtime.SetMutexProfileFraction(-1))
			before := blockEvents(t)
			for range 10 {
				<-time.After(time.Millisecond)
			}
			require.Equal(t, tt.enabled, blockEvents(t) > before)
		})
	}
}

// blockEvents counts the recorded block profile events. The runtime has no
// getter for the block profile rate, and it records nothing while the rate is 0.
func blockEvents(t *testing.T) int64 {
	t.Helper()
	records := make([]runtime.BlockProfileRecord, 10000)
	n, ok := runtime.BlockProfile(records)
	require.True(t, ok, "block profile has %d records", n)
	var count int64
	for _, record := range records[:n] {
		count += record.Count
	}
	return count
}
