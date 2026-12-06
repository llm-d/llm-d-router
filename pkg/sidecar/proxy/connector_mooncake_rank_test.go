/*
Copyright 2025 The llm-d Authors.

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

package proxy

import (
	"testing"

	"github.com/stretchr/testify/require"
)

func TestMooncakeGlobalRank(t *testing.T) {
	tests := []struct {
		name      string
		engineID  string
		wantRank  string
		wantFound bool
	}{
		{name: "vllm uuid suffix", engineID: "8f3e1c2b9a4d_dp6", wantRank: "6", wantFound: true},
		{name: "plain id with suffix", engineID: "engine-abc_dp11", wantRank: "11", wantFound: true},
		{name: "zero suffix", engineID: "engine-abc_dp0", wantRank: "0", wantFound: true},
		{name: "no suffix", engineID: "test-engine-abc123", wantFound: false},
		{name: "sglang style id", engineID: "sgl-engine-20250101_abc", wantFound: false},
		{name: "non numeric suffix", engineID: "engine-abc_dpX", wantFound: false},
		{name: "negative suffix", engineID: "engine-abc_dp-1", wantFound: false},
		{name: "trailing junk suffix", engineID: "engine-abc_dp6x", wantFound: false},
		{name: "empty id", engineID: "", wantFound: false},
		{name: "bare suffix", engineID: "_dp3", wantRank: "3", wantFound: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			rank, ok := mooncakeGlobalRank(tt.engineID)
			require.Equal(t, tt.wantFound, ok)
			require.Equal(t, tt.wantRank, rank)
		})
	}
}

func TestMooncakeEngineMapLookup(t *testing.T) {
	m := &mooncakeEngineMap{
		byRank: map[string]string{
			"0": "engine-abc_dp6", // overlap: local key 0 != global rank 0
			"1": "engine-abc_dp7",
			"5": "engine-abc_dp11",
		},
		byGlobal: map[string]string{
			"6":  "engine-abc_dp6",
			"7":  "engine-abc_dp7",
			"11": "engine-abc_dp11",
		},
	}

	// Global rank wins even where the raw keys overlap the global space.
	rank, ok := m.lookup("6")
	require.True(t, ok)
	require.Equal(t, "engine-abc_dp6", rank)

	rank, ok = m.lookup("11")
	require.True(t, ok)
	require.Equal(t, "engine-abc_dp11", rank)

	// No suffix engines: raw keys remain the only index.
	legacy := &mooncakeEngineMap{byRank: map[string]string{"0": "test-engine-abc123"}}
	rank, ok = legacy.lookup("0")
	require.True(t, ok)
	require.Equal(t, "test-engine-abc123", rank)
	_, ok = legacy.lookup("1")
	require.False(t, ok)

	// Nil map is safe.
	_, ok = (*mooncakeEngineMap)(nil).lookup("0")
	require.False(t, ok)

	// keyFor maps an engine_id back to its raw registry key (the pod-local
	// rank the prefill frontend routes by); unknown ids return unchanged.
	unknown := &mooncakeEngineMap{byEngine: map[string]string{"engine-abc_dp6": "0"}}
	require.Equal(t, "0", unknown.keyFor("engine-abc_dp6"))
	require.Equal(t, "engine-unknown", unknown.keyFor("engine-unknown"))
	// Defensive fallback: nil map (or unknown id) returns the engine_id itself.
	require.Equal(t, "engine-abc_dp6", (*mooncakeEngineMap)(nil).keyFor("engine-abc_dp6"))
}
