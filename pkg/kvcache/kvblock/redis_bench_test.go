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

package kvblock_test

import (
	"context"
	"testing"

	"github.com/alicebob/miniredis/v2"
	"github.com/stretchr/testify/require"

	. "github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
)

func BenchmarkRedisLookup(b *testing.B) {
	b.Run("full_hit_4096_keys", func(b *testing.B) {
		benchmarkRedisLookup(b, 4096, 4096)
	})
	b.Run("early_miss_in_first_chunk", func(b *testing.B) {
		benchmarkRedisLookup(b, 4096, 0)
	})
}

func benchmarkRedisLookup(b *testing.B, requestKeyCount, populatedKeyCount int) {
	server := miniredis.RunT(b)
	index, err := NewRedisIndex(&RedisIndexConfig{Address: server.Addr()})
	require.NoError(b, err)
	redisIndex := index.(*RedisIndex)
	b.Cleanup(func() {
		require.NoError(b, redisIndex.RedisClient.Close())
	})

	keys := make([]BlockHash, requestKeyCount)
	for i := range keys {
		keys[i] = BlockHash(i + 1)
	}
	pod := PodEntry{PodIdentifier: "10.0.0.1:8000", DeviceTier: "gpu"}
	if populatedKeyCount > 0 {
		require.NoError(b, index.Add(context.Background(), nil, keys[:populatedKeyCount], []PodEntry{pod}))
	}

	ctx := context.Background()
	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		if _, err := index.Lookup(ctx, keys, nil); err != nil {
			b.Fatal(err)
		}
	}
}
