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

package thunderagent

import (
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
)

// An empty pool reads fully saturated so the flow controller holds queued
// requests until a pod is Ready; with a pod present the gate stays open.
func TestSaturation(t *testing.T) {
	tests := []struct {
		name      string
		endpoints []fwkdl.Endpoint
		want      float64
	}{
		{name: "nil_endpoints", endpoints: nil, want: 1.0},
		{name: "empty_endpoints", endpoints: []fwkdl.Endpoint{}, want: 1.0},
		{name: "one_endpoint", endpoints: []fwkdl.Endpoint{dlEndpoint("pod-a")}, want: 0.0},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			a := newTestAgent(testConfig())
			require.Equal(t, tc.want, a.Saturation(t.Context(), tc.endpoints))
		})
	}
}

// When a pod stops being reported, its sessions re-enter as new.
func TestPodVanishUnbinds(t *testing.T) {
	a := newTestAgent(testConfig())
	seed(t, a, "s1", "pod-a", 300)
	a.mgr.mu.Lock()
	a.mgr.endpoints["default/pod-a"].updatedAt = time.Now().Add(-2 * endpointStaleAfter)
	a.mgr.mu.Unlock()
	primeFitView(a, dlEndpoint("pod-b"))

	s, ok := sessionOf(a, "s1")
	require.True(t, ok)
	require.Nil(t, s.endpoint)
}
