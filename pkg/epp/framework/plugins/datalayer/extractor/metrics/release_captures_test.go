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
	"slices"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// TestReleaseCaptures scrapes the /metrics output of every engine release
// captured under testdata/releases/<engine>/<version> with the default engine
// configs. A release that renames or drops a family the extractor requires
// fails the subtest named for it.
func TestReleaseCaptures(t *testing.T) {
	files, err := filepath.Glob(filepath.Join("testdata", "releases", "*", "*", "metrics.prom"))
	require.NoError(t, err)
	require.NotEmpty(t, files, "no release captures under testdata/releases")
	for _, file := range files {
		dir := filepath.Dir(file)
		engine := filepath.Base(filepath.Dir(dir))
		t.Run(engine+"_"+filepath.Base(dir), func(t *testing.T) {
			// The mapping registry falls back to vLLM for an engine it does not know.
			require.True(t, slices.ContainsFunc(defaultEngineConfigs, func(c engineConfigParams) bool {
				return c.Name == engine
			}), "unknown built-in engine %q", engine)
			exposition, err := os.ReadFile(file)
			require.NoError(t, err)
			ep, err := scrapeText(t, engine, string(exposition), nil)
			require.NoError(t, err, "a required family is missing or malformed")
			m := ep.GetMetrics()
			assert.Positive(t, m.CacheBlockSize, "KV cache block size")
			assert.Positive(t, m.CacheNumBlocks, "KV cache block count")
			assert.GreaterOrEqual(t, m.KVCacheUsagePercent, 0.0)
			assert.LessOrEqual(t, m.KVCacheUsagePercent, 1.0)
		})
	}
}
