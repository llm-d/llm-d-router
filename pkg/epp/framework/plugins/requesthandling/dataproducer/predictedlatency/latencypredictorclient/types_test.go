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
	"testing/synctest"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/require"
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

func TestConfigFromEnvMaxBulkSize(t *testing.T) {
	defaults := DefaultConfig().MaxBulkSize
	tests := []struct {
		name string
		env  string
		want int
	}{
		{name: "small", env: "75", want: 75},
		{name: "above_100", env: "500", want: 500},
		{name: "server_limit", env: "10000", want: 10000},
		{name: "above_server_limit", env: "10001", want: defaults},
		{name: "zero", env: "0", want: defaults},
		{name: "not_a_number", env: "many", want: defaults},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Setenv("LATENCY_MAX_BULK_SIZE", tt.env)
			require.Equal(t, tt.want, ConfigFromEnv().MaxBulkSize)
		})
	}
}

// The producer sends one row per endpoint of the pool in a single call.
func TestPredictBulkStrictLargePool(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		p := New(DefaultConfig(), logr.Discard())
		defer p.Stop(t.Context())
		p.httpClient.Transport = &predictionRecorder{}

		endpoints := make([]int, 250)
		for i := range endpoints {
			endpoints[i] = i + 1
		}
		got := <-submitPrediction(t.Context(), p, endpoints...)
		require.NoError(t, got.err)
		require.Len(t, got.response.Predictions, len(endpoints))
	})
}
