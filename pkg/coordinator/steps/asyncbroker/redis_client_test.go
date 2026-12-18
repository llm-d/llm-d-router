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
	"context"
	"encoding/json"
	"net/http"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/alicebob/miniredis/v2"
	"github.com/llm-d/llm-d-async/api"
	"github.com/redis/go-redis/v9"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	coordmetrics "github.com/llm-d/llm-d-router/pkg/coordinator/metrics"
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
	assert.Contains(t, err.Error(), "("+strings.ToLower(primaryMR.Addr())+"/0)")
	assert.NotContains(t, err.Error(), "/0/)")
}

func TestRedisClusterAndSentinelTopology(t *testing.T) {
	t.Run("cluster_mode_builds_cluster_client_and_forwards_url_options", func(t *testing.T) {
		rawURL := "valkeys://alice:secret@node-1:6379/0" +
			"?protocol=2&client_name=coord-cluster&max_retries=5" +
			"&min_retry_backoff=15ms&max_retry_backoff=250ms" +
			"&dial_timeout=3s&read_timeout=4s&write_timeout=5s" +
			"&pool_fifo=true&pool_size=24&pool_timeout=6s" +
			"&min_idle_conns=2&max_idle_conns=8&max_active_conns=32&max_concurrent_dials=4" +
			"&conn_max_idle_time=90s&conn_max_lifetime=10m&conn_max_lifetime_jitter=30s" +
			"&skip_verify=true"
		rdb, db, err := newRedisUniversalClient(rawURL, redisModeCluster, []string{"node-2:6379", "node-3:6379"}, "", true)
		require.NoError(t, err)
		t.Cleanup(func() { _ = rdb.Close() })

		assert.Equal(t, 0, db)
		assert.True(t, isClusterClient(rdb))

		cc, ok := rdb.(*redis.ClusterClient)
		require.True(t, ok)
		opts := cc.Options()
		assert.Equal(t, []string{"node-1:6379", "node-2:6379", "node-3:6379"}, opts.Addrs)
		assert.Equal(t, "alice", opts.Username)
		assert.Equal(t, "secret", opts.Password)
		assert.Equal(t, 2, opts.Protocol)
		assert.Equal(t, "coord-cluster", opts.ClientName)
		assert.Equal(t, 5, opts.MaxRetries)
		assert.Equal(t, 15*time.Millisecond, opts.MinRetryBackoff)
		assert.Equal(t, 250*time.Millisecond, opts.MaxRetryBackoff)
		assert.Equal(t, 3*time.Second, opts.DialTimeout)
		assert.Equal(t, 4*time.Second, opts.ReadTimeout)
		assert.Equal(t, 5*time.Second, opts.WriteTimeout)
		assert.True(t, opts.ContextTimeoutEnabled)
		assert.True(t, opts.PoolFIFO)
		assert.Equal(t, 24, opts.PoolSize)
		assert.Equal(t, 6*time.Second, opts.PoolTimeout)
		assert.Equal(t, 2, opts.MinIdleConns)
		assert.Equal(t, 8, opts.MaxIdleConns)
		assert.Equal(t, 32, opts.MaxActiveConns)
		assert.Equal(t, 4, opts.MaxConcurrentDials)
		assert.Equal(t, 90*time.Second, opts.ConnMaxIdleTime)
		assert.Equal(t, 10*time.Minute, opts.ConnMaxLifetime)
		assert.Equal(t, 30*time.Second, opts.ConnMaxLifetimeJitter)
		require.NotNil(t, opts.TLSConfig)
		assert.True(t, opts.TLSConfig.InsecureSkipVerify)
	})

	t.Run("sentinel_mode_builds_failover_client_and_forwards_url_options", func(t *testing.T) {
		rawURL := "redis://bob:pw@sentinel-1:26379/2" +
			"?protocol=2&client_name=coord-sentinel&max_retries=4" +
			"&min_retry_backoff=10ms&max_retry_backoff=200ms" +
			"&dial_timeout=2s&read_timeout=3s&write_timeout=4s" +
			"&pool_fifo=true&pool_size=16&pool_timeout=5s" +
			"&min_idle_conns=1&max_idle_conns=6&max_active_conns=20&max_concurrent_dials=3" +
			"&conn_max_idle_time=60s&conn_max_lifetime=5m&conn_max_lifetime_jitter=15s"
		rdb, db, err := newRedisUniversalClient(rawURL, redisModeSentinel, []string{"sentinel-2:26379"}, " mymaster ", true)
		require.NoError(t, err)
		t.Cleanup(func() { _ = rdb.Close() })

		assert.Equal(t, 2, db)
		assert.False(t, isClusterClient(rdb))
		client, ok := rdb.(*redis.Client)
		require.True(t, ok)

		opts := client.Options()
		assert.Equal(t, 2, opts.DB)
		assert.Equal(t, "bob", opts.Username)
		assert.Equal(t, "pw", opts.Password)
		assert.Equal(t, 2, opts.Protocol)
		assert.Equal(t, "coord-sentinel", opts.ClientName)
		assert.Equal(t, 4, opts.MaxRetries)
		assert.Equal(t, 10*time.Millisecond, opts.MinRetryBackoff)
		assert.Equal(t, 200*time.Millisecond, opts.MaxRetryBackoff)
		assert.Equal(t, 2*time.Second, opts.DialTimeout)
		assert.Equal(t, 3*time.Second, opts.ReadTimeout)
		assert.Equal(t, 4*time.Second, opts.WriteTimeout)
		assert.True(t, opts.ContextTimeoutEnabled)
		assert.True(t, opts.PoolFIFO)
		assert.Equal(t, 16, opts.PoolSize)
		assert.Equal(t, 5*time.Second, opts.PoolTimeout)
		assert.Equal(t, 1, opts.MinIdleConns)
		assert.Equal(t, 6, opts.MaxIdleConns)
		assert.Equal(t, 20, opts.MaxActiveConns)
		assert.Equal(t, 3, opts.MaxConcurrentDials)
		assert.Equal(t, 60*time.Second, opts.ConnMaxIdleTime)
		assert.Equal(t, 5*time.Minute, opts.ConnMaxLifetime)
		assert.Equal(t, 15*time.Second, opts.ConnMaxLifetimeJitter)
	})

	t.Run("redis_endpoint_keys_omit_trailing_slash_without_master_name", func(t *testing.T) {
		keys, err := redisEndpointKeys("valkey://Node-1:6379", redisModeCluster, []string{"node-2:6379"}, "")
		require.NoError(t, err)
		assert.Equal(t, []string{"node-1:6379/0", "node-2:6379/0"}, keys)

		sentinelKeys, err := redisEndpointKeys("redis://sentinel-1:26379/2", redisModeSentinel, nil, " mymaster ")
		require.NoError(t, err)
		assert.Equal(t, []string{"sentinel-1:26379/2/mymaster"}, sentinelKeys)
	})

	t.Run("cluster_hash_tag_helpers_keep_companion_keys_in_same_slot_without_collisions", func(t *testing.T) {
		assert.False(t, hasClusterHashTag("eval:primary"))
		assert.False(t, hasClusterHashTag("eval:{}"))
		assert.True(t, hasClusterHashTag("{eval}:primary"))
		assert.True(t, hasClusterHashTag("eval:{shard1}:primary"))

		assert.NoError(t, validateClusterSlotKey("eval_queue", "eval:primary"))
		assert.NoError(t, validateClusterSlotKey("eval_queue", "{eval}:primary"))
		assert.NoError(t, validateClusterSlotKey("quota", "{quota}:userid:a}b"))
		assert.Error(t, validateClusterSlotKey("eval_queue", "eval:{}"))
		assert.Error(t, validateClusterSlotKey("eval_queue", "eval:a}b"))
		assert.Error(t, validateClusterSlotKey("eval_queue", "eval:{}a{tag}"))
		assert.Error(t, validateClusterSlotKey("quota", "quota:userid:a}b"))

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
				name: "redis_master_name_in_standalone_mode",
				params: map[string]any{
					"redis_url":         "redis://localhost:6379",
					"redis_master_name": "mymaster",
				},
				wantErr: "redis_master_name is only valid with redis_mode sentinel",
			},
			{
				name: "redis_master_name_in_cluster_mode",
				params: map[string]any{
					"redis_url":         "redis://node-1:6379",
					"redis_mode":        redisModeCluster,
					"redis_master_name": "mymaster",
				},
				wantErr: "redis_master_name is only valid with redis_mode sentinel",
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
				name: "sentinel_with_whitespace_master_name",
				params: map[string]any{
					"redis_url":         "redis://sentinel:26379",
					"redis_mode":        redisModeSentinel,
					"redis_master_name": "   ",
				},
				wantErr: "redis_master_name is required when redis_mode is sentinel",
			},
			{
				name: "cluster_with_nonzero_db_rejected",
				params: map[string]any{
					"redis_url":  "valkey://node-1:6379/3",
					"redis_mode": redisModeCluster,
				},
				wantErr: "non-zero Redis DB (3) is not supported with redis_mode cluster",
			},
			{
				name: "eval_transport_cluster_with_nonzero_db_rejected",
				params: map[string]any{
					"redis_url":   "redis://" + primaryMR.Addr(),
					"wakeup_mode": "poll",
					"eval_transport": map[string]any{
						"type": evalTransportTypeValkey,
						"params": map[string]any{
							"redis_url":  "valkey://node-1:6379/2",
							"redis_mode": redisModeCluster,
						},
					},
					"mirroring_config": []any{map[string]any{
						"redis_url": "redis://" + shadowMR.Addr(),
					}},
				},
				wantErr: "eval_transport.params.redis_url: non-zero Redis DB (2) is not supported with redis_mode cluster",
			},
			{
				name: "unix_socket_in_cluster_mode_rejected",
				params: map[string]any{
					"redis_url":  "unix:///tmp/redis.sock",
					"redis_mode": redisModeCluster,
				},
				wantErr: "unix socket URLs are only supported with redis_mode standalone",
			},
			{
				name: "unix_socket_in_sentinel_mode_rejected",
				params: map[string]any{
					"redis_url":         "unix:///tmp/sentinel.sock",
					"redis_mode":        redisModeSentinel,
					"redis_master_name": "mymaster",
				},
				wantErr: "unix socket URLs are only supported with redis_mode standalone",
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
				wantErr: "must not share the same Redis database as primary redis_url (node-2:6379/0)",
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
			{
				name: "cluster_eval_queue_with_empty_hash_tag_rejected",
				params: map[string]any{
					"redis_url":  "valkey://node-1:6379",
					"redis_mode": redisModeCluster,
					"eval_queue": "eval:{}",
					"mirroring_config": []any{map[string]any{
						"redis_url":  "valkey://shadow-1:6379",
						"redis_mode": redisModeCluster,
					}},
				},
				wantErr: `eval_queue: key "eval:{}" contains '}' without a valid Redis Cluster {...} hash tag`,
			},
			{
				name: "cluster_mirror_eval_queue_with_closing_brace_rejected",
				params: map[string]any{
					"redis_url":  "valkey://node-1:6379",
					"redis_mode": redisModeCluster,
					"mirroring_config": []any{map[string]any{
						"redis_url":  "valkey://shadow-1:6379",
						"redis_mode": redisModeCluster,
						"eval_queue": "eval:a}b",
					}},
				},
				wantErr: `mirroring_config[0].eval_queue: key "eval:a}b" contains '}' without a valid Redis Cluster {...} hash tag`,
			},
			{
				name: "dedicated_cluster_eval_transport_rejects_invalid_eval_queue",
				params: map[string]any{
					"redis_url":   "redis://" + primaryMR.Addr(),
					"wakeup_mode": "poll",
					"eval_queue":  "eval:a}b",
					"eval_transport": map[string]any{
						"type": evalTransportTypeValkey,
						"params": map[string]any{
							"redis_url":  "valkey://eval-1:6379",
							"redis_mode": redisModeCluster,
						},
					},
					"mirroring_config": []any{map[string]any{
						"redis_url": "redis://" + shadowMR.Addr(),
					}},
				},
				wantErr: `eval_queue: key "eval:a}b" contains '}' without a valid Redis Cluster {...} hash tag`,
			},
			{
				name: "cluster_eval_queue_ready_list_collision_rejected",
				params: map[string]any{
					"redis_url":  "valkey://node-1:6379",
					"redis_mode": redisModeCluster,
					"eval_queue": "eval:primary",
					"mirroring_config": []any{map[string]any{
						"redis_url":  "valkey://shadow-1:6379",
						"redis_mode": redisModeCluster,
						"eval_queue": "{eval:primary}",
					}},
				},
				wantErr: `mirroring_config[0].eval_queue ready list "{eval:primary}:ready" collides with eval_queue in Redis cluster mode`,
			},
			{
				name: "cluster_quota_tenant_with_closing_brace_rejected",
				params: map[string]any{
					"redis_url":  "valkey://node-1:6379",
					"redis_mode": redisModeCluster,
					"quota": map[string]any{
						"limits": map[string]any{"a}b": 2},
					},
				},
				wantErr: `quota.limits.a}b: key "quota:userid:a}b" contains '}' without a valid Redis Cluster {...} hash tag`,
			},
			{
				name: "cluster_quota_prefix_with_empty_tag_rejected",
				params: map[string]any{
					"redis_url":  "valkey://node-1:6379",
					"redis_mode": redisModeCluster,
					"quota": map[string]any{
						"prefix": "quota:{}:",
					},
				},
				wantErr: `quota: key "quota:{}:userid" contains '}' without a valid Redis Cluster {...} hash tag`,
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

type onGetKeyHook struct {
	targetKey string
	once      atomic.Bool
	afterGet  func()
}

func (h *onGetKeyHook) DialHook(next redis.DialHook) redis.DialHook { return next }

func (h *onGetKeyHook) ProcessHook(next redis.ProcessHook) redis.ProcessHook {
	return func(ctx context.Context, cmd redis.Cmder) error {
		err := next(ctx, cmd)
		if cmd.Name() == "get" && len(cmd.Args()) == 2 {
			if key, ok := cmd.Args()[1].(string); ok && key == h.targetKey && h.once.CompareAndSwap(false, true) {
				h.afterGet()
			}
		}
		return err
	}
}

func (h *onGetKeyHook) ProcessPipelineHook(next redis.ProcessPipelineHook) redis.ProcessPipelineHook {
	return next
}

func TestRedisClusterRuntimePaths(t *testing.T) {
	// miniredis answers CLUSTER SLOTS as a single-node cluster, so a genuine
	// *redis.ClusterClient exercises every cluster-specific code path in go test.
	primaryMR := miniredis.RunT(t)
	shadowMR := miniredis.RunT(t)

	rawStep, err := New(nil, map[string]any{
		"redis_url":   "valkey://" + primaryMR.Addr(),
		"redis_mode":  redisModeCluster,
		"wakeup_mode": "auto",
		"quota": map[string]any{
			"limits": map[string]any{"gold": 1},
		},
		"mirroring_config": []any{map[string]any{
			"redis_url":  "valkey://" + shadowMR.Addr(),
			"redis_mode": redisModeCluster,
		}},
	})
	require.NoError(t, err)
	step := rawStep.(*Step)
	t.Cleanup(func() { _ = step.Close() })

	assert.True(t, isClusterClient(step.rdb))
	assert.Nil(t, step.waiter, "wakeup_mode: auto must fall back to polling in Redis cluster mode")

	t.Run("quota_acquire_and_release_use_cluster_guard_keys", func(t *testing.T) {
		cls, release, err := step.quota.classify(t.Context(), "gold")
		require.NoError(t, err)
		assert.Equal(t, asyncClassificationReserved, cls)
		require.NotNil(t, release)

		val, err := primaryMR.Get("quota:userid:gold")
		require.NoError(t, err)
		assert.Equal(t, "1", val)

		// Second concurrent request overflows while the first slot is held.
		cls2, release2, err := step.quota.classify(t.Context(), "gold")
		require.NoError(t, err)
		assert.Equal(t, asyncClassificationOverflow, cls2)
		assert.Nil(t, release2)

		release()
		val, err = primaryMR.Get("quota:userid:gold")
		require.NoError(t, err)
		assert.Equal(t, "0", val)

		var taggedGuards int
		for _, k := range primaryMR.Keys() {
			if strings.HasPrefix(k, "quota-call:{quota:userid:gold}:") {
				taggedGuards++
			}
			assert.False(t, strings.HasPrefix(k, "quota-call:quota:userid:gold:"),
				"untagged standalone guard key %q must not be written in cluster mode", k)
		}
		assert.GreaterOrEqual(t, taggedGuards, 2, "both acquire and release must write cluster-tagged guard keys")
	})

	t.Run("store_eval_script_uses_cluster_tagged_ready_lists", func(t *testing.T) {
		primaryRec := EvalRecord{
			RequestID:  "req-eval-1",
			Tenant:     "gold",
			Model:      "m1",
			Mode:       string(asyncModePassthrough),
			Pool:       coordmetrics.MirrorPoolPrimary,
			StatusCode: http.StatusOK,
			Payload:    `{"ok":"primary"}`,
		}
		shadowRec := EvalRecord{
			RequestID:  "req-eval-1",
			Tenant:     "gold",
			Model:      "m1",
			Mode:       string(asyncModePassthrough),
			Pool:       coordmetrics.MirrorPoolShadow,
			StatusCode: http.StatusOK,
			Payload:    `{"ok":"shadow"}`,
		}
		require.NoError(t, step.evalTransport.store(t.Context(), defaultPrimaryEvalQueue, "gold:req-eval-1", primaryRec))
		require.NoError(t, step.evalTransport.store(t.Context(), defaultShadowEvalQueue, "gold:req-eval-1", shadowRec))

		assert.Equal(t, `{"ok":"primary"}`, mustUnmarshalEvalRecord(t, primaryMR.HGet(defaultPrimaryEvalQueue, "gold:req-eval-1")).Payload)
		assert.Equal(t, `{"ok":"shadow"}`, mustUnmarshalEvalRecord(t, primaryMR.HGet(defaultShadowEvalQueue, "gold:req-eval-1")).Payload)

		primaryReady, err := primaryMR.List("{eval:primary}:ready")
		require.NoError(t, err)
		assert.Equal(t, []string{"gold:req-eval-1"}, primaryReady)
		assert.False(t, primaryMR.Exists("eval:primary:ready"))

		shadowReady, err := primaryMR.List("{eval:shadow}:ready")
		require.NoError(t, err)
		assert.Equal(t, []string{"gold:req-eval-1"}, shadowReady)
		assert.False(t, primaryMR.Exists("eval:shadow:ready"))
	})

	t.Run("revive_cancelled_cluster_branch_and_cas_generation_guard", func(t *testing.T) {
		// Matching cancel and active tokens revive the request and delete the cancel marker.
		eidMatch := "gold:req-revive-match"
		require.NoError(t, primaryMR.Set(api.RequestCancellationKey(eidMatch), "tok-1"))
		require.NoError(t, primaryMR.Set(api.RequestActiveTokenKey(eidMatch), "tok-1"))
		revived, err := step.reviveCancelled(t.Context(), eidMatch)
		require.NoError(t, err)
		assert.True(t, revived)
		assert.False(t, primaryMR.Exists(api.RequestCancellationKey(eidMatch)))

		// Mismatched tokens do not revive or delete the cancellation marker.
		eidMismatch := "gold:req-revive-mismatch"
		require.NoError(t, primaryMR.Set(api.RequestCancellationKey(eidMismatch), "tok-1"))
		require.NoError(t, primaryMR.Set(api.RequestActiveTokenKey(eidMismatch), "tok-2"))
		revived, err = step.reviveCancelled(t.Context(), eidMismatch)
		require.NoError(t, err)
		assert.False(t, revived)
		assert.True(t, primaryMR.Exists(api.RequestCancellationKey(eidMismatch)))

		// Cross-generation race: if a newer submission replaces cancelKey with tok-2
		// after reviveCancelled reads activeKey == tok-1, the single-key CAS Lua script
		// must leave tok-2 intact and return revived == false.
		eidRace := "gold:req-revive-race"
		cancelKey := api.RequestCancellationKey(eidRace)
		activeKey := api.RequestActiveTokenKey(eidRace)
		require.NoError(t, primaryMR.Set(cancelKey, "tok-1"))
		require.NoError(t, primaryMR.Set(activeKey, "tok-1"))
		step.rdb.AddHook(&onGetKeyHook{
			targetKey: activeKey,
			afterGet: func() {
				_ = primaryMR.Set(cancelKey, "tok-2")
			},
		})
		revived, err = step.reviveCancelled(t.Context(), eidRace)
		require.NoError(t, err)
		assert.False(t, revived)
		gotCancel, err := primaryMR.Get(cancelKey)
		require.NoError(t, err)
		assert.Equal(t, "tok-2", gotCancel, "CAS script must not clobber a newer generation's cancellation marker")
	})

	t.Run("sweep_primary_pending_deletes_expired_prompt_keys_individually_and_claims_ready", func(t *testing.T) {
		past := float64(time.Now().Add(-time.Minute).Unix())
		future := float64(time.Now().Add(time.Hour).Unix())

		expired1 := "gold:req-expired-1"
		expired2 := "gold:req-expired-2"
		readyID := "gold:req-ready-1"

		_, err := primaryMR.ZAdd(mirrorPrimaryPendingKey, past, expired1)
		require.NoError(t, err)
		_, err = primaryMR.ZAdd(mirrorPrimaryPendingKey, past, expired2)
		require.NoError(t, err)
		require.NoError(t, primaryMR.Set(mirrorPrimaryReqKey(expired1), `{"prompt":"old-1"}`))
		require.NoError(t, primaryMR.Set(mirrorPrimaryReqKey(expired2), `{"prompt":"old-2"}`))

		_, err = primaryMR.ZAdd(mirrorPrimaryPendingKey, future, readyID)
		require.NoError(t, err)
		require.NoError(t, primaryMR.Set(mirrorPrimaryReqKey(readyID), `{"prompt":"live"}`))
		rawMeta, err := json.Marshal(mirroredReqMeta{
			Tenant: "gold",
			Model:  "m1",
			Mode:   asyncModeEnqueue,
		})
		require.NoError(t, err)
		require.NoError(t, primaryMR.Set(mirrorMetaKey(readyID), string(rawMeta)))
		rawRes, err := json.Marshal(api.ResultMessage{
			ID:         readyID,
			StatusCode: http.StatusOK,
			Payload:    `{"choices":[{"text":"done"}]}`,
		})
		require.NoError(t, err)
		_, err = primaryMR.Lpush(resultKeyPrefix+readyID, string(rawRes))
		require.NoError(t, err)

		step.mirrors.sweepPrimaryPendingOnce(t.Context())

		assert.False(t, primaryMR.Exists(mirrorPrimaryReqKey(expired1)))
		assert.False(t, primaryMR.Exists(mirrorPrimaryReqKey(expired2)))
		assert.False(t, primaryMR.Exists(mirrorPrimaryReqKey(readyID)))

		assert.False(t, primaryMR.Exists(mirrorPrimaryPendingKey))

		require.Eventually(t, func() bool {
			return primaryMR.HGet(defaultPrimaryEvalQueue, readyID) != ""
		}, 3*time.Second, 20*time.Millisecond)

		rec := mustUnmarshalEvalRecord(t, primaryMR.HGet(defaultPrimaryEvalQueue, readyID))
		assert.Equal(t, `{"prompt":"live"}`, rec.RequestPayload)
		assert.Equal(t, `{"choices":[{"text":"done"}]}`, rec.Payload)

		readyList, err := primaryMR.List("{eval:primary}:ready")
		require.NoError(t, err)
		assert.Contains(t, readyList, readyID)
	})
}

func mustUnmarshalEvalRecord(t *testing.T, raw string) EvalRecord {
	t.Helper()
	var rec EvalRecord
	require.NoError(t, json.Unmarshal([]byte(raw), &rec))
	return rec
}
