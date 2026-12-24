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

package latencypredictorclient

import (
	"slices"
	"testing"
)

// An empty entry would become a load-balancing target with no scheme or host.
func TestConfigFromEnvPredictionURLs(t *testing.T) {
	defaults := DefaultConfig().PredictionURLs
	tests := []struct {
		name string
		env  string
		want []string
	}{
		{name: "single_url", env: "http://a:8001", want: []string{"http://a:8001"}},
		{name: "spaces_trimmed", env: " http://a:8001 , http://b:8002 ", want: []string{"http://a:8001", "http://b:8002"}},
		{name: "trailing_comma", env: "http://a:8001,", want: []string{"http://a:8001"}},
		{name: "leading_comma", env: ",http://a:8001", want: []string{"http://a:8001"}},
		{name: "doubled_comma", env: "http://a:8001,,http://b:8002", want: []string{"http://a:8001", "http://b:8002"}},
		{name: "only_separators", env: " , ", want: defaults},
		{name: "only_spaces", env: " ", want: defaults},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Setenv("PREDICTION_SERVER_URL", tt.env)
			if got := ConfigFromEnv().PredictionURLs; !slices.Equal(got, tt.want) {
				t.Errorf("PREDICTION_SERVER_URL=%q: PredictionURLs = %q, want %q", tt.env, got, tt.want)
			}
		})
	}
}
