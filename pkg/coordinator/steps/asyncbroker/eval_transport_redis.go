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
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"

	"github.com/redis/go-redis/v9"

	coordmetrics "github.com/llm-d/llm-d-router/pkg/coordinator/metrics"
)

const defaultEvalMaxEntries int64 = 10000

func init() {
	registerEvalTransport(evalTransportTypeRedis, newRedisEvalTransport)
	registerEvalTransport(evalTransportTypeValkey, newRedisEvalTransport)
}

// storeEvalScript atomically writes an EvalRecord into the durable evaluation
// hash keyed by entryKey (KEYS[1]), pushes entryKey onto the companion ready
// list (KEYS[2]) on first insertion, bounds both structures to maxEntries
// (ARGV[3] > 0) by evicting the oldest IDs from both list and hash, and
// optionally applies ttlSeconds (ARGV[4] > 0) to both keys.
//
//nolint:dupword // Lua nested block terminators.
var storeEvalScript = redis.NewScript(`
local isNew = redis.call("HSET", KEYS[1], ARGV[1], ARGV[2])
if isNew == 1 then
  redis.call("LPUSH", KEYS[2], ARGV[1])
end
local evictedCount = 0
local maxEntries = tonumber(ARGV[3])
if maxEntries and maxEntries > 0 then
  local curLen = redis.call("LLEN", KEYS[2])
  while curLen > maxEntries do
    local evicted = redis.call("RPOP", KEYS[2])
    if not evicted then
      break
    end
    redis.call("HDEL", KEYS[1], evicted)
    evictedCount = evictedCount + 1
    curLen = curLen - 1
  end
end
local ttlSeconds = tonumber(ARGV[4])
if ttlSeconds and ttlSeconds > 0 then
  redis.call("EXPIRE", KEYS[1], ttlSeconds)
  redis.call("EXPIRE", KEYS[2], ttlSeconds)
end
return evictedCount
`)

func evalReadyListKey(evalQueue string, cluster bool) string {
	if cluster {
		return clusterSlotTag(evalQueue) + ":ready"
	}
	return evalQueue + ":ready"
}

type redisEvalTransportParams struct {
	// RedisURL optionally points at a dedicated Redis or Valkey instance
	// (redis://, rediss://, valkey://, valkeys://) for evaluation queues. When
	// empty, the transport reuses the async-broker's primary client.
	RedisURL string `json:"redis_url,omitempty"`
	// RedisMode selects the topology when RedisURL is set: standalone
	// (default), cluster, or sentinel.
	RedisMode string `json:"redis_mode,omitempty"`
	// RedisAddrs lists additional cluster seed nodes or sentinel addresses
	// beyond the host in RedisURL.
	RedisAddrs []string `json:"redis_addrs,omitempty"`
	// RedisMasterName is the sentinel-monitored master name (required when
	// redis_mode is sentinel).
	RedisMasterName string `json:"redis_master_name,omitempty"`
	// MaxEntries bounds the number of entries retained per evaluation queue
	// (ring buffer evicting oldest entries from both the hash and :ready list).
	// Defaults to 10000; set to 0 to disable bounding.
	MaxEntries *int64 `json:"max_entries,omitempty"`
	// TTLSeconds optionally sets a sliding key-level expiration (in seconds)
	// on both the evaluation hash and :ready list on each write. Zero disables
	// key-level TTL.
	TTLSeconds int64 `json:"ttl_seconds,omitempty"`
}

type redisEvalTransport struct {
	rdb        redis.UniversalClient
	owned      bool
	cluster    bool
	maxEntries int64
	ttlSeconds int64
}

func newRedisEvalTransport(params map[string]any, deps evalTransportDeps) (evalTransport, error) {
	var cfg redisEvalTransportParams
	if len(params) > 0 {
		raw, err := json.Marshal(params)
		if err != nil {
			return nil, fmt.Errorf("eval_transport.params: %w", err)
		}
		dec := json.NewDecoder(bytes.NewReader(raw))
		dec.DisallowUnknownFields()
		if err := dec.Decode(&cfg); err != nil {
			return nil, fmt.Errorf("eval_transport.params: %w", err)
		}
	}

	maxEntries := defaultEvalMaxEntries
	if cfg.MaxEntries != nil {
		if *cfg.MaxEntries < 0 {
			return nil, fmt.Errorf("eval_transport.params.max_entries must not be negative, got %d", *cfg.MaxEntries)
		}
		maxEntries = *cfg.MaxEntries
	}
	if cfg.TTLSeconds < 0 {
		return nil, fmt.Errorf("eval_transport.params.ttl_seconds must not be negative, got %d", cfg.TTLSeconds)
	}

	if cfg.RedisURL != "" {
		if err := validateRedisTopology("eval_transport.params.", cfg.RedisURL, cfg.RedisMode, cfg.RedisAddrs, cfg.RedisMasterName); err != nil {
			return nil, err
		}
		rdb, _, err := newRedisUniversalClient(cfg.RedisURL, cfg.RedisMode, cfg.RedisAddrs, cfg.RedisMasterName, false)
		if err != nil {
			return nil, fmt.Errorf("eval_transport.params.redis_url: %w", err)
		}
		return &redisEvalTransport{
			rdb:        rdb,
			owned:      true,
			cluster:    isClusterClient(rdb),
			maxEntries: maxEntries,
			ttlSeconds: cfg.TTLSeconds,
		}, nil
	}

	if deps.primaryRedis == nil {
		return nil, errors.New("redis/valkey eval transport requires either eval_transport.params.redis_url or a primary Redis/Valkey client")
	}
	return &redisEvalTransport{
		rdb:        deps.primaryRedis,
		owned:      false,
		cluster:    isClusterClient(deps.primaryRedis),
		maxEntries: maxEntries,
		ttlSeconds: cfg.TTLSeconds,
	}, nil
}

func (t *redisEvalTransport) store(ctx context.Context, queue, entryKey string, rec EvalRecord) error {
	raw, err := json.Marshal(rec)
	if err != nil {
		return fmt.Errorf("marshal eval record: %w", err)
	}
	evicted, err := storeEvalScript.Run(ctx, t.rdb, []string{queue, evalReadyListKey(queue, t.cluster)}, entryKey, string(raw), t.maxEntries, t.ttlSeconds).Int64()
	if err != nil {
		return err
	}
	coordmetrics.AddMirrorEvalEvicted(rec.Pool, evicted)
	return nil
}

func (t *redisEvalTransport) exists(ctx context.Context, queue, entryKey string) (bool, error) {
	return t.rdb.HExists(ctx, queue, entryKey).Result()
}

func (t *redisEvalTransport) close() error {
	if t.owned && t.rdb != nil {
		return t.rdb.Close()
	}
	return nil
}
