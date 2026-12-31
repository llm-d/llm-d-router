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

package runner

import (
	"flag"
	"net/http"
	"runtime"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	runserver "github.com/llm-d/llm-d-router/pkg/epp/server"
)

// TestPprofProfileRatesApplied sets process-wide profile rates, so it must not
// run in parallel with other tests.
func TestPprofProfileRatesApplied(t *testing.T) {
	if flag.Lookup("test.blockprofile").Value.String() != "" {
		t.Skip("changes the block profile rate that -blockprofile needs")
	}
	managerPath := func(t *testing.T, override func(*runserver.Options)) {
		server, _ := newDrainTestBackend(t, &atomic.Bool{})
		opts := newDrainTestOptions(server)
		opts.ConfigText = `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- type: random-picker
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: random-picker
`
		override(opts)
		setupDrainTestRunner(t.Context(), t, opts)
	}
	fileDiscoveryPath := func(t *testing.T, override func(*runserver.Options)) {
		url, _, _ := startFileDiscoveryForEndpointsAPI(t, false, override)
		client := &http.Client{Timeout: 2 * time.Second}
		require.Eventually(t, func() bool {
			resp, err := client.Get(url)
			if err != nil {
				return false
			}
			_ = resp.Body.Close()
			return true
		}, 5*time.Second, 10*time.Millisecond, "metrics server did not accept connections")
	}

	tests := []struct {
		name              string
		start             func(*testing.T, func(*runserver.Options))
		startMutex        int
		startBlock        int
		enablePprof       bool
		mutexFraction     int
		blockRate         int
		wantMutexFraction int
		wantBlockSamples  bool
	}{
		{name: "manager_rates_set", start: managerPath, enablePprof: true, mutexFraction: 7, blockRate: 1, wantMutexFraction: 7, wantBlockSamples: true},
		{name: "manager_mutex_only", start: managerPath, enablePprof: true, mutexFraction: 7, wantMutexFraction: 7},
		{name: "manager_block_only", start: managerPath, enablePprof: true, blockRate: 1, wantBlockSamples: true},
		{name: "manager_default_rates", start: managerPath, startMutex: 3, startBlock: 1, enablePprof: true},
		{name: "manager_pprof_disabled_keeps_rates", start: managerPath, startMutex: 3, startBlock: 1, wantMutexFraction: 3, wantBlockSamples: true},
		{name: "manager_pprof_disabled", start: managerPath, mutexFraction: 7, blockRate: 1},
		{name: "file_discovery_rates_set", start: fileDiscoveryPath, enablePprof: true, mutexFraction: 7, blockRate: 1, wantMutexFraction: 7, wantBlockSamples: true},
		{name: "file_discovery_default_rates", start: fileDiscoveryPath, enablePprof: true},
		{name: "file_discovery_pprof_disabled", start: fileDiscoveryPath, mutexFraction: 7, blockRate: 1},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			previous := runtime.SetMutexProfileFraction(tt.startMutex)
			runtime.SetBlockProfileRate(tt.startBlock)
			t.Cleanup(func() {
				runtime.SetMutexProfileFraction(previous)
				runtime.SetBlockProfileRate(0)
			})

			tt.start(t, func(opts *runserver.Options) {
				opts.EnablePprof = tt.enablePprof
				opts.PprofMutexProfileFraction = tt.mutexFraction
				opts.PprofBlockProfileRate = tt.blockRate
			})

			require.Equal(t, tt.wantMutexFraction, runtime.SetMutexProfileFraction(-1))
			before := blockSamples(t)
			waitForBlockSample()
			require.Equal(t, tt.wantBlockSamples, blockSamples(t) > before)
		})
	}
}

// waitForBlockSample blocks its goroutine repeatedly, because a single timer can
// fire before the receive starts to wait.
func waitForBlockSample() {
	for range 10 {
		<-time.After(time.Millisecond)
	}
}

// blockSamples counts the block profile events recorded inside
// waitForBlockSample. The runtime has no getter for the block profile rate.
func blockSamples(t *testing.T) int64 {
	t.Helper()
	records := make([]runtime.BlockProfileRecord, 10000)
	n, ok := runtime.BlockProfile(records)
	require.True(t, ok, "block profile has %d records", n)
	var count int64
	for _, record := range records[:n] {
		frames := runtime.CallersFrames(record.Stack())
		for {
			frame, more := frames.Next()
			if strings.HasSuffix(frame.Function, ".waitForBlockSample") {
				count += record.Count
			}
			if !more {
				break
			}
		}
	}
	return count
}
