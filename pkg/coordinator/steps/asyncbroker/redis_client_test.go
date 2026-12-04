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

package asyncbroker

import (
	"testing"

	"github.com/alicebob/miniredis/v2"
	"github.com/redis/go-redis/v9"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestValkeyURLNormalizationAndTransportAlias(t *testing.T) {
	assert.Equal(t, "redis://valkey:6379/0", normalizeRedisURL("valkey://valkey:6379/0"))
	assert.Equal(t, "rediss://user:pass@valkey:6379", normalizeRedisURL("valkeys://user:pass@valkey:6379"))
	assert.Equal(t, "redis://localhost:6379", normalizeRedisURL("redis://localhost:6379"))

	primaryMR := miniredis.RunT(t)
	shadowMR := miniredis.RunT(t)
	evalMR := miniredis.RunT(t)

	// Verify valkey:// URLs and eval_transport.type=valkey work end-to-end.
	rawStep, err := New(nil, map[string]any{
		"redis_url":   "valkey://" + primaryMR.Addr(),
		"wakeup_mode": "poll",
		"eval_transport": map[string]any{
			"type": evalTransportTypeValkey,
			"params": map[string]any{
				"redis_url": "valkey://" + evalMR.Addr(),
			},
		},
		"mirroring_config": []any{map[string]any{
			"redis_url": "valkey://" + shadowMR.Addr(),
		}},
	})
	require.NoError(t, err)
	step := rawStep.(*Step)
	t.Cleanup(func() { _ = step.Close() })

	// valkey:// and redis:// targeting the same endpoint must still be caught as colliding.
	_, err = New(nil, map[string]any{
		"redis_url":   "valkey://" + primaryMR.Addr(),
		"wakeup_mode": "poll",
		"mirroring_config": []any{map[string]any{
			"redis_url": "redis://" + primaryMR.Addr(),
		}},
	})
	require.Error(t, err)
	assert.Contains(t, err.Error(), "must not share the same Redis database")
}

func TestRedisClusterAndSentinelTopology(t *testing.T) {
	t.Run("cluster_mode_builds_cluster_client_and_defaults_db_to_0", func(t *testing.T) {
		rdb, db, err := newRedisUniversalClient("valkey://node-1:6379/3", redisModeCluster, []string{"node-2:6379", "node-3:6379"}, "", true)
		require.NoError(t, err)
		t.Cleanup(func() { _ = rdb.Close() })

		assert.Equal(t, 0, db)
		assert.True(t, isClusterClient(rdb))
	})

	t.Run("sentinel_mode_builds_failover_client", func(t *testing.T) {
		rdb, db, err := newRedisUniversalClient("redis://sentinel-1:26379/2", redisModeSentinel, []string{"sentinel-2:26379"}, "mymaster", false)
		require.NoError(t, err)
		t.Cleanup(func() { _ = rdb.Close() })

		assert.Equal(t, 2, db)
		assert.False(t, isClusterClient(rdb))
		_, isClient := rdb.(*redis.Client)
		assert.True(t, isClient)
	})

	t.Run("cluster_hash_tag_helpers_keep_companion_keys_in_same_slot_without_collisions", func(t *testing.T) {
		assert.False(t, hasClusterHashTag("eval:primary"))
		assert.False(t, hasClusterHashTag("eval:{}"))
		assert.True(t, hasClusterHashTag("{eval}:primary"))
		assert.True(t, hasClusterHashTag("eval:{shard1}:primary"))

		assert.Equal(t, "eval:primary:ready", evalReadyListKey("eval:primary", false))
		assert.Equal(t, "{eval:primary}:ready", evalReadyListKey("eval:primary", true))
		assert.Equal(t, "{eval}:primary:ready", evalReadyListKey("{eval}:primary", true))
		assert.Equal(t, "{eval}:shadow:ready", evalReadyListKey("{eval}:shadow", true))
		assert.NotEqual(t, evalReadyListKey("{eval}:primary", true), evalReadyListKey("{eval}:shadow", true))

		assert.Equal(t, "quota-call:quota:team:gold:tok1", quotaCallGuardKey("quota:team:gold", "tok1", false))
		assert.Equal(t, "quota-call:{quota:team:gold}:tok1", quotaCallGuardKey("quota:team:gold", "tok1", true))
		assert.Equal(t, "quota-call:quota:{team}:gold:tok1", quotaCallGuardKey("quota:{team}:gold", "tok1", true))
	})

	t.Run("invalid_topology_configs_are_rejected", func(t *testing.T) {
		primaryMR := miniredis.RunT(t)
		shadowMR := miniredis.RunT(t)
		cases := []struct {
			name    string
			params  map[string]any
			wantErr string
		}{
			{
				name: "unknown_redis_mode",
				params: map[string]any{
					"redis_url":  "redis://localhost:6379",
					"redis_mode": "mesh",
				},
				wantErr: "redis_mode must be standalone, cluster, or sentinel",
			},
			{
				name: "redis_addrs_in_standalone_mode",
				params: map[string]any{
					"redis_url":   "redis://localhost:6379",
					"redis_addrs": []any{"node-2:6379"},
				},
				wantErr: "redis_addrs is only valid with redis_mode cluster or sentinel",
			},
			{
				name: "empty_redis_addrs_entry",
				params: map[string]any{
					"redis_url":   "redis://node-1:6379",
					"redis_mode":  redisModeCluster,
					"redis_addrs": []any{""},
				},
				wantErr: "redis_addrs[0] must not be empty",
			},
			{
				name: "sentinel_without_master_name",
				params: map[string]any{
					"redis_url":  "redis://sentinel:26379",
					"redis_mode": redisModeSentinel,
				},
				wantErr: "redis_master_name is required when redis_mode is sentinel",
			},
			{
				name: "wakeup_mode_notify_rejected_in_cluster_mode",
				params: map[string]any{
					"redis_url":   "redis://node-1:6379",
					"redis_mode":  redisModeCluster,
					"wakeup_mode": "notify",
				},
				wantErr: "wakeup_mode notify is not supported with redis_mode cluster",
			},
			{
				name: "cluster_primary_and_shadow_sharing_partial_seed_set_rejected",
				params: map[string]any{
					"redis_url":   "valkey://node-1:6379",
					"redis_mode":  redisModeCluster,
					"redis_addrs": []any{"node-2:6379"},
					"mirroring_config": []any{map[string]any{
						"redis_url":   "redis://node-2:6379",
						"redis_mode":  redisModeCluster,
						"redis_addrs": []any{"node-3:6379"},
					}},
				},
				wantErr: "must not share the same Redis database",
			},
			{
				name: "eval_transport_topology_without_redis_url_rejected",
				params: map[string]any{
					"redis_url":   "redis://" + primaryMR.Addr(),
					"wakeup_mode": "poll",
					"eval_transport": map[string]any{
						"type": evalTransportTypeValkey,
						"params": map[string]any{
							"redis_mode": redisModeCluster,
						},
					},
					"mirroring_config": []any{map[string]any{
						"redis_url": "redis://" + shadowMR.Addr(),
					}},
				},
				wantErr: "eval_transport.params.redis_url is required",
			},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				_, err := New(nil, tc.params)
				require.Error(t, err)
				assert.Contains(t, err.Error(), tc.wantErr)
			})
		}
	})
}
