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

package api

import "testing"

func TestChoose(t *testing.T) {
	baseline := Prediction{TTFT: 400, TPOT: 30}
	tests := []struct {
		name         string
		base         Prediction
		alternatives map[string]Prediction
		want         string
	}{
		{"inclusive_5000_ms", baseline, map[string]Prediction{"ap-nd": {5400, 20}}, "ap-nd"},
		{"over_ttft_budget", baseline, map[string]Prediction{"ap-nd": {5400.1, 20}}, "nvidia"},
		{"no_e2e_improvement", baseline, map[string]Prediction{"amd": {900, 30}}, "nvidia"},
		{"e2e_tie_retains_fallback", baseline, map[string]Prediction{"amd": baseline}, "nvidia"},
		{"whole_path_wins", baseline, map[string]Prediction{"ap-nd": {1300, 24}, "np-ad": {6500, 1}, "amd": {250, 18}}, "amd"},
		{"reverse_path_eligible", baseline, map[string]Prediction{"ap-nd": {1300, 24}, "np-ad": {900, 18}, "amd": {250, 29}}, "np-ad"},
		{"stable_endpoint_ties", baseline, map[string]Prediction{"amd/b": {250, 19}, "amd/a": {250, 19}}, "amd/a"},
		{"unavailable_baseline", Prediction{}, map[string]Prediction{"amd": {900, 10}}, "nvidia"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			tc.alternatives["nvidia"] = tc.base
			if got := Choose("nvidia", tc.alternatives, 513); got != tc.want {
				t.Fatalf("selected %q, want %q", got, tc.want)
			}
		})
	}
	if got := Choose("nvidia", map[string]Prediction{"nvidia": {400, 0}, "amd": {300, 0}}, 1); got != "amd" {
		t.Fatalf("single-token path selected %q, want amd", got)
	}
}
