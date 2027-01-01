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

package kvblock

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strconv"
	"strings"

	"github.com/redis/go-redis/v9"
	"k8s.io/apimachinery/pkg/util/sets"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
)

// RedisIndexConfig holds the configuration for the RedisIndex.
type RedisIndexConfig struct {
	Address string `json:"address,omitempty"` // Redis server address
}

func DefaultRedisIndexConfig() *RedisIndexConfig {
	return &RedisIndexConfig{
		Address: "redis://127.0.0.1:6379",
	}
}

// NewRedisIndex creates a new RedisIndex instance.
func NewRedisIndex(config *RedisIndexConfig) (Index, error) {
	if config == nil {
		config = DefaultRedisIndexConfig()
	}

	// Default to the redis:// prefix for backward compatibility.
	needsPrefix := !strings.HasPrefix(config.Address, "redis://") &&
		!strings.HasPrefix(config.Address, "rediss://") &&
		!strings.HasPrefix(config.Address, "unix://")
	if needsPrefix {
		config.Address = "redis://" + config.Address
	}

	redisOpt, err := redis.ParseURL(config.Address)
	if err != nil {
		return nil, fmt.Errorf("failed to parse redis URL: %w", err)
	}

	redisClient := redis.NewClient(redisOpt)
	if err := redisClient.Ping(context.Background()).Err(); err != nil {
		return nil, fmt.Errorf("failed to connect to redis: %w", err)
	}

	return &RedisIndex{
		RedisClient: redisClient,
	}, nil
}

// RedisIndex implements the Index interface
// using Redis as the backend for KV block indexing.
type RedisIndex struct {
	RedisClient *redis.Client
}

var _ Index = &RedisIndex{}

// Lookup starts with a bounded pipeline and grows it for warm prefixes. A miss
// ends the prefix chain, so later chunks should not be sent to Redis.
const (
	redisLookupInitialChunkSize = 256
	redisLookupMaxChunkSize     = 4096
)

// pruneEngineKeyScript atomically deletes each engine key mapping whose
// associated request key hashes are all empty. This prevents a TOCTOU race
// where a concurrent Add could insert into a request key between checking and
// deleting. KEYS holds one group per engine key: the engine key
// ("engine:<hash>") followed by its request key hashes. ARGV[1] is the
// interior mark (EmptyBlockHash) and ARGV[i+1] the number of request keys in
// group i. Returns the number of engine keys pruned.
//
// The group is read before the script runs, so an Add in between may map the
// engine key to another request key. A mapping is pruned only while its sorted
// set still holds exactly the request keys of the group, besides the interior
// mark: otherwise the script would check only the old request keys and drop
// the new mapping.
var pruneEngineKeyScript = redis.NewScript(`
	local pruned = 0
	local idx = 1
	for i = 2, #ARGV do
		local n = tonumber(ARGV[i])
		local members = n
		if redis.call('ZSCORE', KEYS[idx], ARGV[1]) then
			members = n + 1
		end
		local prune = redis.call('ZCARD', KEYS[idx]) == members
		for j = idx + 1, idx + n do
			if not prune then
				break
			end
			if not redis.call('ZSCORE', KEYS[idx], KEYS[j]) or redis.call('HLEN', KEYS[j]) > 0 then
				prune = false
			end
		end
		if prune then
			redis.call('DEL', KEYS[idx])
			pruned = pruned + 1
		end
		idx = idx + n + 1
	end
	return pruned
`)

// Lookup receives a list of keys and a set of pod identifiers,
// and retrieves the filtered pods associated with those keys.
// The filtering is done based on the pod identifiers provided.
// If the podIdentifierSet is empty, all pods are returned.
//
// It returns:
// 1. A map where the keys are those in (1) and the values are pod-identifiers.
// 2. An error if any occurred during the operation.
func (r *RedisIndex) Lookup(ctx context.Context, requestKeys []BlockHash,
	podIdentifierSet sets.Set[string],
) (map[BlockHash][]PodEntry, error) {
	if len(requestKeys) == 0 {
		return make(map[BlockHash][]PodEntry), nil
	}

	logger := log.FromContext(ctx).WithName("kvblock.RedisIndex.Lookup")
	podsPerKey := make(map[BlockHash][]PodEntry)

	filterPods := len(podIdentifierSet) > 0 // predicate for filtering
	chunkSize := redisLookupInitialChunkSize
	var results []*redis.StringSliceCmd

	for chunkStart := 0; chunkStart < len(requestKeys); {
		chunkEnd := min(chunkStart+chunkSize, len(requestKeys))
		pipe := r.RedisClient.Pipeline()
		chunkLen := chunkEnd - chunkStart
		if cap(results) < chunkLen {
			results = make([]*redis.StringSliceCmd, chunkLen)
		} else {
			results = results[:chunkLen]
		}

		// Queue an HKeys command for each key in this chunk. HKeys gets all
		// field names for one request key.
		for i, key := range requestKeys[chunkStart:chunkEnd] {
			results[i] = pipe.HKeys(ctx, key.String())
		}

		_, execErr := pipe.Exec(ctx)
		if execErr != nil && isPipelineFailure(results) {
			// At least one command failed with something other than a per-key
			// type conflict: the pipeline round-trip itself broke (for example
			// the connection dropped), not just one key. There is no partial
			// result worth salvaging.
			return nil, fmt.Errorf("redis pipeline execution failed: %w", execErr)
		}

		for idx, cmd := range results {
			key := requestKeys[chunkStart+idx]

			// cmd.Result() returns the slice of strings (pod IDs) which is the first layer in the mapping.
			pods, cmdErr := cmd.Result()
			if cmdErr != nil {
				if !errors.Is(cmdErr, redis.Nil) {
					logger.Error(cmdErr, "failed to get pods for key", "key", key)
				}

				return podsPerKey, nil // early stop since prefix-chain breaks here
			}

			var filteredPods []PodEntry
			for _, p := range pods {
				decoded, ok := decodeRedisPodField(p)
				if !ok || decoded.Speculative {
					continue
				}
				if !filterPods || podIdentifierSet.Has(decoded.PodIdentifier) {
					filteredPods = append(filteredPods, decoded.PodEntry)
				}
			}

			if len(filteredPods) == 0 {
				logger.V(logging.TRACE).Info("no pods found for key, cutting search", "key", key)
				return podsPerKey, nil // early stop since prefix-chain breaks here
			}

			podsPerKey[key] = filteredPods
		}

		chunkStart = chunkEnd
		chunkSize = min(chunkSize*2, redisLookupMaxChunkSize)
	}

	return podsPerKey, nil
}

// isPipelineFailure reports whether a non-nil pipe.Exec error is a
// transport/server-level failure rather than per-key type conflicts. A
// connection, timeout, or server-wide failure fails at least one command
// with an error other than WRONGTYPE; a key-type collision (for example a
// stale key of the wrong type sharing the request-key namespace) only ever
// produces WRONGTYPE, even when it is the only key in the batch.
func isPipelineFailure(results []*redis.StringSliceCmd) bool {
	for _, cmd := range results {
		if err := cmd.Err(); err != nil && !redis.HasErrorPrefix(err, "WRONGTYPE") {
			return true
		}
	}
	return false
}

// Add adds a set of keys and their associated pod entries to the index backend.
// If engineKeys is nil, only requestKey -> PodEntry mappings are created (no engineKey -> requestKey mapping).
// This is used for speculative entries where engine keys are not yet known.
// When engineKeys is non-nil, the mapping type is inferred from the ratio of array lengths.
// It is not transactional: a failed call may leave some request keys or engine
// key mappings written. Nothing is rolled back.
func (r *RedisIndex) Add(ctx context.Context, engineKeys, requestKeys []BlockHash, entries []PodEntry, geometry ...EngineGeometry) error {
	pipe := r.RedisClient.Pipeline()
	if _, err := queueRedisAdd(ctx, pipe, engineKeys, requestKeys, entries, geometry...); err != nil {
		return err
	}
	if _, err := pipe.Exec(ctx); err != nil {
		return fmt.Errorf("failed to add entries to Redis: %w", err)
	}

	return nil
}

// queueRedisAdd queues the writes of RedisIndex.Add on pipe and returns the
// engine key mappings among them.
func queueRedisAdd(ctx context.Context, pipe redis.Pipeliner, engineKeys, requestKeys []BlockHash,
	entries []PodEntry, geometry ...EngineGeometry,
) (map[BlockHash][]BlockHash, error) {
	if len(requestKeys) == 0 || len(entries) == 0 {
		return nil, fmt.Errorf("no keys or entries provided for adding to index")
	}

	// Pre-encode pod fields once so multi-key adds do not re-marshal per key.
	fieldValues := make([]any, 0, len(entries)*2)
	for _, entry := range entries {
		field, err := encodeRedisPodField(entry)
		if err != nil {
			return nil, err
		}
		fieldValues = append(fieldValues, field, "")
	}

	// RedisClient is a single-node *redis.Client, so queuing requestKey HSETs
	// before engineKey ZADDs in one Pipeline keeps FIFO execution order:
	// HLEN(requestKey) > 0 holds before the engine mapping is written, so a
	// concurrent pruneEngineKeyScript cannot delete a mapping whose pod entry
	// is not yet present. Supporting ClusterClient later still requires
	// handling concurrent per-shard pipeline dispatch and multi-key
	// pruneEngineKeyScript.

	// Store requestKey -> PodEntry mappings first.
	for _, requestKey := range requestKeys {
		pipe.HSet(ctx, requestKey.String(), fieldValues...)
	}

	// Build engine->request mappings when engine keys are provided.
	// The ratio of array lengths determines the mapping type:
	//   equal  (4 eng, 4 req) -> 1:1   E0->R0, E1->R1, ...
	//   many:1 (4 eng, 1 req) -> E0->R0, E1->R0, E2->R0, E3->R0
	//   1:many (1 eng, 4 req) -> E0->[R0, R1, R2, R3]
	var mappings map[BlockHash][]BlockHash
	if engineKeys != nil {
		mappings = engineToRequestMapping(engineKeys, requestKeys, geometry...)
		var members []redis.Z
		for ek, rks := range mappings {
			members = members[:0]
			for j, rk := range rks {
				members = append(members, redis.Z{Score: float64(j), Member: rk.String()})
			}
			pipe.ZAdd(ctx, redisEngineKey(ek), members...)
		}
	}

	return mappings, nil
}

var errNothingToEvict = errors.New("no keys or entries provided for eviction from index")

// Evict removes keys and their associated pod entries from the index backend.
// keyType indicates whether the keys are EngineKeys (each resolved independently
// via the engine→request mapping) or RequestKeys (used directly).
// It is not transactional: a failed call may leave the request keys partially
// evicted and every engine key mapping in place. Nothing is rolled back.
func (r *RedisIndex) Evict(ctx context.Context, keyType KeyType, keys []BlockHash, entries []PodEntry) error {
	if len(keys) == 0 || len(entries) == 0 {
		return errNothingToEvict
	}

	switch keyType {
	case EngineKey:
		groups, err := r.GetRequestKeys(ctx, keys)
		if err != nil {
			return err
		}

		var allRks []BlockHash
		for _, rks := range groups {
			allRks = append(allRks, rks...)
		}

		if len(allRks) == 0 {
			return nil
		}
		if err := r.evictPodsFromRequestKeys(ctx, allRks, entries); err != nil {
			return err
		}
		_, err = r.pruneEngineKeys(ctx, keys, groups)
		return err
	case RequestKey:
		return r.evictPodsFromRequestKeys(ctx, keys, entries)
	default:
		return fmt.Errorf("unknown key type: %d", keyType)
	}
}

// pruneEngineKeys runs pruneEngineKeyScript over engineKeys. groups holds the
// request keys mapped to each engine key, aligned with engineKeys as
// GetRequestKeys returns them. Engine keys with no mapping are skipped. It
// returns the number of engine keys pruned.
func (r *RedisIndex) pruneEngineKeys(ctx context.Context, engineKeys []BlockHash, groups [][]BlockHash) (int64, error) {
	scriptKeys, scriptArgs := pruneScriptInput(engineKeys, groups)
	if len(scriptKeys) == 0 {
		return 0, nil
	}
	pruned, err := pruneEngineKeyScript.Run(ctx, r.RedisClient, scriptKeys, scriptArgs...).Int64()
	if err != nil && !errors.Is(err, redis.Nil) {
		return 0, fmt.Errorf("failed to prune engine key mappings: %w", err)
	}
	return pruned, nil
}

// pruneScriptInput returns the KEYS and ARGV of pruneEngineKeyScript for the
// engine keys that have a mapping in groups.
func pruneScriptInput(engineKeys []BlockHash, groups [][]BlockHash) (scriptKeys []string, scriptArgs []any) {
	scriptArgs = []any{EmptyBlockHash.String()}
	for i, rks := range groups {
		if len(rks) == 0 {
			continue
		}
		scriptKeys = append(scriptKeys, redisEngineKey(engineKeys[i]))
		scriptArgs = append(scriptArgs, len(rks))
		for _, rk := range rks {
			scriptKeys = append(scriptKeys, rk.String())
		}
	}
	return scriptKeys, scriptArgs
}

// evictPodsFromRequestKeys removes the given pod entries from the request keys
// in one pipeline.
func (r *RedisIndex) evictPodsFromRequestKeys(ctx context.Context, requestKeys []BlockHash, entries []PodEntry) error {
	pipe := r.RedisClient.Pipeline()
	if err := queueRedisEvict(ctx, pipe, requestKeys, entries); err != nil {
		return err
	}
	if _, err := pipe.Exec(ctx); err != nil {
		return fmt.Errorf("failed to evict entries from Redis: %w", err)
	}
	return nil
}

// queueRedisEvict queues the removal of the pod entries from the request keys
// on pipe.
func queueRedisEvict(ctx context.Context, pipe redis.Pipeliner, requestKeys []BlockHash, entries []PodEntry) error {
	fields := make([]string, 0, len(entries))
	for _, entry := range entries {
		field, err := encodeRedisPodField(entry)
		if err != nil {
			return err
		}
		fields = append(fields, field)
	}

	for _, requestKey := range requestKeys {
		pipe.HDel(ctx, requestKey.String(), fields...)
	}

	// HDEL deletes the hash once no fields remain, so emptied request keys
	// need no separate cleanup: https://redis.io/docs/latest/commands/hdel/
	return nil
}

func encodeRedisPodField(entry PodEntry) (string, error) {
	value, err := json.Marshal(entry)
	if err != nil {
		return "", fmt.Errorf("failed to encode pod entry for Redis: %w", err)
	}
	return string(value), nil
}

// redisPodField decodes a Redis hash field. Speculative is decoded on the wire
// type so Lookup skips speculative rows stored in Redis independently of
// PodEntry's fields.
type redisPodField struct {
	PodEntry
	Speculative bool
}

func decodeRedisPodField(field string) (redisPodField, bool) {
	var decoded redisPodField
	if err := json.Unmarshal([]byte(field), &decoded); err != nil {
		return redisPodField{}, false
	}

	return decoded, true
}

// GetRequestKeys returns the request keys mapped to each engine key, aligned
// with engineKeys, in one pipeline. An engine key with no mapping yields an
// empty slice.
func (r *RedisIndex) GetRequestKeys(ctx context.Context, engineKeys []BlockHash) ([][]BlockHash, error) {
	groups, err := r.readMappings(ctx, engineKeys)
	if err != nil {
		return nil, err
	}
	for i, members := range groups {
		groups[i] = trimInteriorMark(members)
	}
	return groups, nil
}

// readMappings returns the sorted set members of each engine key in score
// order, with the interior mark, in one pipeline.
func (r *RedisIndex) readMappings(ctx context.Context, engineKeys []BlockHash) ([][]BlockHash, error) {
	pipe := r.RedisClient.Pipeline()
	cmds := make([]*redis.StringSliceCmd, len(engineKeys))
	for i, key := range engineKeys {
		cmds[i] = pipe.ZRange(ctx, redisEngineKey(key), 0, -1)
	}
	if _, err := pipe.Exec(ctx); err != nil && !errors.Is(err, redis.Nil) {
		return nil, fmt.Errorf("failed to resolve engine keys: %w", err)
	}

	groups := make([][]BlockHash, len(engineKeys))
	for i, cmd := range cmds {
		vals, err := cmd.Result()
		if err != nil && !errors.Is(err, redis.Nil) {
			return nil, fmt.Errorf("failed to resolve engine key %s: %w", engineKeys[i], err)
		}
		rks := make([]BlockHash, 0, len(vals))
		for _, val := range vals {
			hash, err := strconv.ParseUint(val, 10, 64)
			if err != nil {
				return nil, fmt.Errorf("invalid hash format: %s", val)
			}
			rks = append(rks, BlockHash(hash))
		}
		groups[i] = rks
	}
	return groups, nil
}

// GetRequestKey returns the last request key (highest score) associated with the given engineKey.
func (r *RedisIndex) GetRequestKey(ctx context.Context, engineKey BlockHash) (BlockHash, error) {
	vals, err := r.RedisClient.ZRangeArgs(ctx, redis.ZRangeArgs{
		Key:   redisEngineKey(engineKey),
		Start: 0,
		Stop:  0,
		Rev:   true,
	}).Result()
	if err != nil {
		return EmptyBlockHash, err
	}
	if len(vals) == 0 {
		return lastRequestKey(engineKey, nil)
	}

	hash, err := strconv.ParseUint(vals[0], 10, 64)
	if err != nil {
		return EmptyBlockHash, fmt.Errorf("invalid hash format: %s", vals[0])
	}
	return lastRequestKey(engineKey, []BlockHash{BlockHash(hash)})
}

// lastRequestKey returns the last of the members mapped to engineKey. The error
// wraps ErrNoRequestKey when there is none or it is the interior mark.
func lastRequestKey(engineKey BlockHash, members []BlockHash) (BlockHash, error) {
	if len(members) == 0 {
		return EmptyBlockHash, fmt.Errorf("%w: engine key not found: %s", ErrNoRequestKey, engineKey.String())
	}
	last := members[len(members)-1]
	if last == EmptyBlockHash {
		return EmptyBlockHash, fmt.Errorf("%w: engine key %s ends inside a canonical block", ErrNoRequestKey, engineKey.String())
	}
	return last, nil
}

const redisEngineKeyPrefix = "engine:"

func redisEngineKey(engineKey BlockHash) string {
	return redisEngineKeyPrefix + engineKey.String()
}

// execClearPipeline sends the queued commands and names the key of the first
// one that failed.
func execClearPipeline(ctx context.Context, pipe redis.Pipeliner, op string) error {
	cmds, err := pipe.Exec(ctx)
	if err == nil {
		return nil
	}
	for _, cmd := range cmds {
		if cmd.Err() != nil {
			return fmt.Errorf("clear %s failed for %v: %w", op, cmd.Args()[1], err)
		}
	}
	// A Redis error during connection setup is not set on any command.
	return fmt.Errorf("clear %s failed: %w", op, err)
}

// Clear removes every hash field for the pod on deviceTiers, or on every device
// tier when none is given, across all request-key hashes. Each field is a
// JSON-encoded PodEntry, so matching decodes the field, whatever its group or
// variant. It pages the keyspace with SCAN (skipping non-hash keys) and pipelines
// the HKEYS and HDELs in groups of keys, then prunes the engine key mappings
// whose request keys are all empty: no BlockRemoved follows for the cleared
// blocks, so Evict would never prune them. O(keyspace), but Clear is rare and
// off the Lookup/Add hot path. It deletes from the shared store, so one call
// covers every replica, but it is not atomic: a field that a concurrent Add
// writes before the HDEL of its key can be lost.
func (r *RedisIndex) Clear(ctx context.Context, podIdentifier string, deviceTiers ...string) error {
	logger := log.FromContext(ctx).WithName("kvblock.RedisIndex.Clear").WithValues("deviceTiers", deviceTiers)

	const scanBatch int64 = 1024
	// Bounds the replies held in memory and the gap between HKEYS and HDEL.
	const clearPipelineKeys = 128
	removed := 0
	var cursor uint64
	for {
		keys, next, err := r.RedisClient.ScanType(ctx, cursor, "*", scanBatch, "hash").Result()
		if err != nil {
			return fmt.Errorf("clear scan failed: %w", err)
		}
		for group := range slices.Chunk(keys, clearPipelineKeys) {
			pipe := r.RedisClient.Pipeline()
			reads := make([]*redis.StringSliceCmd, len(group))
			for i, key := range group {
				reads[i] = pipe.HKeys(ctx, key)
			}
			if err := execClearPipeline(ctx, pipe, "hkeys"); err != nil {
				return err
			}

			matched := 0
			for i, key := range group {
				var stale []string
				for _, field := range reads[i].Val() {
					if entry, ok := decodeRedisPodField(field); ok && entry.PodIdentifier == podIdentifier && entry.onTiers(deviceTiers) {
						stale = append(stale, field)
					}
				}
				if len(stale) > 0 {
					pipe.HDel(ctx, key, stale...)
					matched += len(stale)
				}
			}
			// Exec sends nothing when no key in the group holds the pod.
			if err := execClearPipeline(ctx, pipe, "hdel"); err != nil {
				return err
			}
			removed += matched
		}

		if cursor = next; cursor == 0 {
			break
		}
	}

	pruned, err := r.pruneOrphanedEngineKeys(ctx, scanBatch)
	if err != nil {
		return err
	}

	logger.Info("cleared pod from index", "pod", podIdentifier, "removed", removed, "prunedEngineKeys", pruned)
	return nil
}

// pruneOrphanedEngineKeys pages the engine key sorted sets with SCAN and
// deletes each mapping whose request keys are all empty. It returns the number
// of engine keys pruned.
func (r *RedisIndex) pruneOrphanedEngineKeys(ctx context.Context, scanBatch int64) (int64, error) {
	var pruned int64
	var cursor uint64
	for {
		keys, next, err := r.RedisClient.ScanType(ctx, cursor, redisEngineKeyPrefix+"*", scanBatch, "zset").Result()
		if err != nil {
			return pruned, fmt.Errorf("clear engine key scan failed: %w", err)
		}

		engineKeys := make([]BlockHash, 0, len(keys))
		for _, key := range keys {
			hash, err := strconv.ParseUint(strings.TrimPrefix(key, redisEngineKeyPrefix), 10, 64)
			if err != nil {
				continue // not an engine key written by this index
			}
			engineKeys = append(engineKeys, BlockHash(hash))
		}
		if len(engineKeys) > 0 {
			groups, err := r.GetRequestKeys(ctx, engineKeys)
			if err != nil {
				return pruned, err
			}
			n, err := r.pruneEngineKeys(ctx, engineKeys, groups)
			if err != nil {
				return pruned, err
			}
			pruned += n
		}

		if cursor = next; cursor == 0 {
			break
		}
	}
	return pruned, nil
}
