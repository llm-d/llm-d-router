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
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// TestGlydFixture reads a /metrics page captured from Glyd v0.42.0 serving
// ibm-granite/granite-4.2-3b with --context 4096 --kv-host-memory 1 and 12 requests in flight.
// The fixture is trimmed to the mapped families.
func TestGlydFixture(t *testing.T) {
	exposition, err := os.ReadFile(filepath.Join("testdata", "glyd.prom"))
	require.NoError(t, err)

	ep, err := scrapeText(t, "glyd", string(exposition), nil)
	require.NoError(t, err, "Extract")

	m := ep.GetMetrics()
	assert.Equal(t, 10, m.WaitingQueueSize, "WaitingQueueSize")
	assert.Equal(t, 2, m.RunningRequestsSize, "RunningRequestsSize")
	assert.InDelta(t, 0.5, m.KVCacheUsagePercent, 1e-9, "KVCacheUsagePercent")
	assert.Equal(t, 16, m.CacheBlockSize, "CacheBlockSize")
	assert.Equal(t, 1024, m.CacheNumBlocks, "CacheNumBlocks")
	assert.Equal(t, 13104, m.KvCacheMaxTokenCapacity, "KvCacheMaxTokenCapacity")
}

// A server that keeps no evicted blocks in host memory does not report the second info family.
func TestGlydWithoutHostTierExtractsWithoutErrors(t *testing.T) {
	const page = `# TYPE glyd_queue_depth gauge
glyd_queue_depth 0
# TYPE glyd_sequences_running gauge
glyd_sequences_running 0
# TYPE glyd_kv_cache_usage_ratio gauge
glyd_kv_cache_usage_ratio 0
# TYPE glyd_cache_config_info gauge
glyd_cache_config_info{block_size="16",num_gpu_blocks="8192"} 1
`
	ep, err := scrapeText(t, "glyd", page, nil)
	require.NoError(t, err, "Extract")
	assert.Equal(t, 8192, ep.GetMetrics().CacheNumBlocks, "CacheNumBlocks")
	assert.Equal(t, 0, ep.GetMetrics().KvCacheMaxTokenCapacity, "KvCacheMaxTokenCapacity")
}
