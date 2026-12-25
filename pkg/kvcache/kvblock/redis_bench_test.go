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

func BenchmarkRedisAdd(b *testing.B) {
	b.Run("with_engine_keys_16", func(b *testing.B) {
		benchmarkRedisAdd(b, 16, true)
	})
	b.Run("with_engine_keys_64", func(b *testing.B) {
		benchmarkRedisAdd(b, 64, true)
	})
	b.Run("with_engine_keys_256", func(b *testing.B) {
		benchmarkRedisAdd(b, 256, true)
	})
	b.Run("request_keys_only_64", func(b *testing.B) {
		benchmarkRedisAdd(b, 64, false)
	})
}

func benchmarkRedisAdd(b *testing.B, keyCount int, withEngineKeys bool) {
	server := miniredis.RunT(b)
	index, err := NewRedisIndex(&RedisIndexConfig{Address: server.Addr()})
	require.NoError(b, err)
	redisIndex := index.(*RedisIndex)
	b.Cleanup(func() {
		require.NoError(b, redisIndex.RedisClient.Close())
	})

	reqKeys := make([]BlockHash, keyCount)
	for i := range reqKeys {
		reqKeys[i] = BlockHash(i + 1)
	}
	var engKeys []BlockHash
	if withEngineKeys {
		engKeys = make([]BlockHash, keyCount)
		for i := range engKeys {
			engKeys[i] = BlockHash(100_000 + i + 1)
		}
	}
	entries := []PodEntry{{PodIdentifier: "10.0.0.1:8000", DeviceTier: "gpu"}}

	ctx := b.Context()
	b.ReportAllocs()
	for b.Loop() {
		if err := index.Add(ctx, engKeys, reqKeys, entries); err != nil {
			b.Fatal(err)
		}
	}
}
