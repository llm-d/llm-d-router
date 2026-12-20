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

package metrics

import (
	"slices"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// TestOverridableHistogramNames pins the set of histograms
// metrics.histogramBuckets accepts. A histogram added to or removed from
// registration has to move this list deliberately.
func TestOverridableHistogramNames(t *testing.T) {
	want := []string{
		"llm_d_epp_cross_replica_publish_cycle_duration_seconds",
		"llm_d_epp_datalayer_poll_duration_seconds",
		"llm_d_epp_extproc_stream_duration_seconds",
		"llm_d_epp_flow_control_dispatch_cycle_duration_seconds",
		"llm_d_epp_flow_control_request_enqueue_duration_seconds",
		"llm_d_epp_flow_control_request_queue_duration_seconds",
		"llm_d_epp_flow_control_resumed_request_queue_duration_seconds",
		"llm_d_epp_flow_control_revocation_confirmation_seconds",
		"llm_d_epp_kv_cache_events_processing_lag_seconds",
		"llm_d_epp_kv_cache_events_snapshot_load_duration_seconds",
		"llm_d_epp_kv_cache_index_clear_duration_seconds",
		"llm_d_epp_kv_cache_index_lookup_latency_seconds",
		"llm_d_epp_plugin_duration_seconds",
		"llm_d_epp_request_cached_tokens",
		"llm_d_epp_request_duration_seconds",
		"llm_d_epp_request_input_tokens",
		"llm_d_epp_request_ntpot_seconds",
		"llm_d_epp_request_output_tokens",
		"llm_d_epp_request_processing_duration_seconds",
		"llm_d_epp_request_size_bytes",
		"llm_d_epp_request_streaming_itl_seconds",
		"llm_d_epp_request_streaming_tpot_seconds",
		"llm_d_epp_request_ttft_seconds",
		"llm_d_epp_response_processing_duration_seconds",
		"llm_d_epp_response_size_bytes",
	}
	require.True(t, slices.IsSorted(want), "the expected list must be sorted")
	assert.Equal(t, want, OverridableHistogramNames())
}

func TestIsOverridableHistogram(t *testing.T) {
	assert.True(t, IsOverridableHistogram("llm_d_epp_request_duration_seconds"))
	assert.True(t, IsOverridableHistogram(RequestTPOTHistogramName))
	assert.True(t, IsOverridableHistogram(RequestITLHistogramName))
	assert.False(t, IsOverridableHistogram("llm_d_epp_no_such_metric"))
	assert.False(t, IsOverridableHistogram("request_duration_seconds"))
}
