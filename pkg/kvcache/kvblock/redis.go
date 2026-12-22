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

	idx := &RedisIndex{RedisClient: redisClient}
	// Legacy rows stored an empty hash value and decode as span 1. A shared
	// index keeps those partial-hit credits until the rows are rewritten, so
	// drop pre-span index data once and let pods reannounce.
	if err := idx.migrateRetrievalSchema(context.Background()); err != nil {
		return nil, err
	}
	return idx, nil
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
// ("engine:<hash>") followed by its request key hashes. ARGV[i] is the number
// of request keys in group i. Returns the number of engine keys pruned.
var pruneEngineKeyScript = redis.NewScript(`
	local pruned = 0
	local idx = 1
	for i = 1, #ARGV do
		local n = tonumber(ARGV[i])
		local allEmpty = true
		for j = idx + 1, idx + n do
			if redis.call('HLEN', KEYS[j]) > 0 then
				allEmpty = false
				break
			end
		end
		if allEmpty then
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
	var results []*redis.MapStringStringCmd

	for chunkStart := 0; chunkStart < len(requestKeys); {
		chunkEnd := min(chunkStart+chunkSize, len(requestKeys))
		pipe := r.RedisClient.Pipeline()
		chunkLen := chunkEnd - chunkStart
		if cap(results) < chunkLen {
			results = make([]*redis.MapStringStringCmd, chunkLen)
		} else {
			results = results[:chunkLen]
		}

		// HGetAll returns field values so retrieval spans are available for scoring.
		for i, key := range requestKeys[chunkStart:chunkEnd] {
			results[i] = pipe.HGetAll(ctx, key.String())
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

			fields, cmdErr := cmd.Result()
			if cmdErr != nil {
				if !errors.Is(cmdErr, redis.Nil) {
					logger.Error(cmdErr, "failed to get pods for key", "key", key)
				}

				return podsPerKey, nil // early stop since prefix-chain breaks here
			}

			if len(fields) == 0 {
				// Prefix end is the common case; keep it off the default verbosity.
				logger.V(logging.TRACE).Info("no pods found for key, cutting search", "key", key)
				return podsPerKey, nil
			}

			var filteredPods []PodEntry
			for field, value := range fields {
				decoded, ok := decodeRedisPodField(field, value)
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
func isPipelineFailure[C interface{ Err() error }](results []C) bool {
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
func (r *RedisIndex) Add(ctx context.Context, engineKeys, requestKeys []BlockHash, entries []PodEntry, geometry ...EngineGeometry) error {
	if len(requestKeys) == 0 || len(entries) == 0 {
		return fmt.Errorf("no keys or entries provided for adding to index")
	}
	if unsupportedRetrievalGeometry(geometry) {
		return fmt.Errorf("engine block size %d is not a multiple of canonical block size %d",
			geometry[0].BlockSize, geometry[0].CanonicalBlockSize)
	}

	// MULTI/EXEC applies the mappings and the pod entries together, so
	// pruneEngineKeyScript cannot run between them and delete a mapping whose
	// pod entries this call has not written yet.
	pipe := r.RedisClient.TxPipeline()

	// Build engine->request mappings when engine keys are provided.
	// The ratio of array lengths determines the mapping type:
	//   equal  (4 eng, 4 req) -> 1:1   E0->R0, E1->R1, ...
	//   many:1 (4 eng, 1 req) -> E0->R0, E1->R0, E2->R0, E3->R0
	//   1:many (1 eng, 4 req) -> E0->[R0, R1, R2, R3]
	if engineKeys != nil {
		mappings := engineToRequestMapping(engineKeys, requestKeys, geometry...)
		for ek, rks := range mappings {
			for j, rk := range rks {
				pipe.ZAdd(ctx, redisEngineKey(ek), redis.Z{Score: float64(j), Member: rk.String()})
			}
		}
	}

	units := requestKeyRetrievalUnits(engineKeys, requestKeys, geometry...)

	// Store requestKey -> PodEntry mappings for all request keys.
	// Hash field is the identity (without retrieval geometry) so Evict can
	// match; the value carries span and offset for scoring.
	for _, requestKey := range requestKeys {
		redisKey := requestKey.String()
		unit := retrievalUnit{span: 1}
		if units != nil {
			unit = units[requestKey]
		}
		for _, entry := range entries {
			keyed := entry
			if unit.span > 1 {
				if keyed.RetrievalSpan < 1 {
					keyed.RetrievalSpan = unit.span
				}
				keyed.RetrievalOffset = unit.offset
			}
			field, err := encodeRedisPodFieldIdentity(keyed)
			if err != nil {
				return err
			}
			pipe.HSet(ctx, redisKey, field, encodeRedisRetrieval(keyed.RetrievalSpan, keyed.RetrievalOffset))
		}
	}

	if _, err := pipe.Exec(ctx); err != nil {
		return fmt.Errorf("failed to add entries to Redis: %w", err)
	}

	return nil
}

// Evict removes keys and their associated pod entries from the index backend.
// keyType indicates whether the keys are EngineKeys (each resolved independently
// via the engine→request mapping) or RequestKeys (used directly).
// It is not transactional: a failed call may leave the request keys partially
// evicted and every engine key mapping in place. Nothing is rolled back.
func (r *RedisIndex) Evict(ctx context.Context, keyType KeyType, keys []BlockHash, entries []PodEntry) error {
	if len(keys) == 0 || len(entries) == 0 {
		return fmt.Errorf("no keys or entries provided for eviction from index")
	}

	switch keyType {
	case EngineKey:
		groups, err := r.GetRequestKeys(ctx, keys)
		if err != nil {
			return err
		}

		// scriptKeys and groupSizes carry the per-engine-key layout that
		// pruneEngineKeyScript expects. Engine keys with no mapping are skipped.
		var allRks []BlockHash
		var scriptKeys []string
		var groupSizes []interface{}
		for i, rks := range groups {
			if len(rks) == 0 {
				continue
			}
			scriptKeys = append(scriptKeys, redisEngineKey(keys[i]))
			groupSizes = append(groupSizes, len(rks))
			for _, rk := range rks {
				scriptKeys = append(scriptKeys, rk.String())
			}
			allRks = append(allRks, rks...)
		}

		if len(allRks) == 0 {
			return nil
		}
		if err := r.evictPodsFromRequestKeys(ctx, allRks, entries); err != nil {
			return err
		}
		if err := pruneEngineKeyScript.Run(ctx, r.RedisClient, scriptKeys, groupSizes...).Err(); err != nil && !errors.Is(err, redis.Nil) {
			return fmt.Errorf("failed to prune engine key mappings: %w", err)
		}
		return nil
	case RequestKey:
		return r.evictPodsFromRequestKeys(ctx, keys, entries)
	default:
		return fmt.Errorf("unknown key type: %d", keyType)
	}
}

// evictPodsFromRequestKeys removes the given pod entries from the request keys
// in one pipeline.
func (r *RedisIndex) evictPodsFromRequestKeys(ctx context.Context, requestKeys []BlockHash, entries []PodEntry) error {
	fields := make([]string, 0, len(entries))
	for _, entry := range entries {
		field, err := encodeRedisPodFieldIdentity(entry)
		if err != nil {
			return err
		}
		fields = append(fields, field)
	}

	pipe := r.RedisClient.Pipeline()
	for _, requestKey := range requestKeys {
		pipe.HDel(ctx, requestKey.String(), fields...)
	}

	if _, err := pipe.Exec(ctx); err != nil {
		return fmt.Errorf("failed to evict entries from Redis: %w", err)
	}

	// HDEL deletes the hash once no fields remain, so emptied request keys
	// need no separate cleanup: https://redis.io/docs/latest/commands/hdel/
	return nil
}

func encodeRedisPodFieldIdentity(entry PodEntry) (string, error) {
	identity := entry
	identity.RetrievalSpan = 0
	identity.RetrievalOffset = 0
	value, err := json.Marshal(identity)
	if err != nil {
		return "", fmt.Errorf("failed to encode pod entry for Redis: %w", err)
	}
	return string(value), nil
}

// redisPodField decodes a Redis hash field. Speculative is decoded on the wire
// type so Lookup skips speculative rows stored in Redis independently of
// PodEntry's fields. The hash value carries a retrieval span when it is set.
type redisPodField struct {
	PodEntry
	Speculative bool
}

func decodeRedisPodField(field, value string) (redisPodField, bool) {
	var decoded redisPodField
	if err := json.Unmarshal([]byte(field), &decoded); err != nil {
		return redisPodField{}, false
	}
	if span, offset, ok := decodeRedisRetrieval(value); ok {
		decoded.RetrievalSpan = span
		decoded.RetrievalOffset = offset
	}
	// Empty values are independently retrievable rows written after the
	// retrieval-schema migration. Pre-migration rows are removed on connect.
	return decoded, true
}

// redisRetrievalSchemaKey marks an index whose rows carry retrieval span and
// offset. It is a string key, so hash scans leave it alone.
const redisRetrievalSchemaKey = "kvblock:retrieval-schema"
const redisRetrievalSchemaVersion = "2"

func encodeRedisRetrieval(span, offset int) string {
	if span <= 1 {
		return ""
	}
	return strconv.Itoa(span) + ":" + strconv.Itoa(offset)
}

func decodeRedisRetrieval(value string) (span, offset int, ok bool) {
	if value == "" {
		return 0, 0, false
	}
	spanText, offsetText, hasOffset := strings.Cut(value, ":")
	span, err := strconv.Atoi(spanText)
	if err != nil || span <= 1 {
		return 0, 0, false
	}
	if hasOffset {
		offset, err = strconv.Atoi(offsetText)
		if err != nil || offset < 0 {
			offset = 0
		}
	}
	return span, offset, true
}

// migrateRetrievalSchema deletes index rows written before retrieval spans
// were stored. Those rows have empty values and would otherwise score a
// partial multi-key block as a hit. The marker makes the scan run once.
func (r *RedisIndex) migrateRetrievalSchema(ctx context.Context) error {
	current, err := r.RedisClient.Get(ctx, redisRetrievalSchemaKey).Result()
	if err == nil && current == redisRetrievalSchemaVersion {
		return nil
	}
	if err != nil && !errors.Is(err, redis.Nil) {
		return fmt.Errorf("failed to read retrieval schema: %w", err)
	}

	var cursor uint64
	for {
		keys, next, scanErr := r.RedisClient.Scan(ctx, cursor, "*", 1024).Result()
		if scanErr != nil {
			return fmt.Errorf("retrieval schema scan failed: %w", scanErr)
		}
		for _, key := range keys {
			if key == redisRetrievalSchemaKey {
				continue
			}
			if strings.HasPrefix(key, "engine:") {
				if delErr := r.RedisClient.Del(ctx, key).Err(); delErr != nil {
					return fmt.Errorf("retrieval schema delete failed for %s: %w", key, delErr)
				}
				continue
			}
			fields, hErr := r.RedisClient.HKeys(ctx, key).Result()
			if hErr != nil {
				// Non-hash keys belong to other users of this Redis.
				continue
			}
			indexRow := false
			for _, field := range fields {
				if entry, ok := decodeRedisPodField(field, ""); ok && entry.PodIdentifier != "" {
					indexRow = true
					break
				}
			}
			if indexRow {
				if delErr := r.RedisClient.Del(ctx, key).Err(); delErr != nil {
					return fmt.Errorf("retrieval schema delete failed for %s: %w", key, delErr)
				}
			}
		}
		if cursor = next; cursor == 0 {
			break
		}
	}
	if err := r.RedisClient.Set(ctx, redisRetrievalSchemaKey, redisRetrievalSchemaVersion, 0).Err(); err != nil {
		return fmt.Errorf("failed to write retrieval schema: %w", err)
	}
	return nil
}

// GetRequestKeys returns the request keys mapped to each engine key, aligned
// with engineKeys, in one pipeline. An engine key with no mapping yields an
// empty slice.
func (r *RedisIndex) GetRequestKeys(ctx context.Context, engineKeys []BlockHash) ([][]BlockHash, error) {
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
			// cmds is built 1:1 with engineKeys; bound-check for gosec G602.
			ek := EmptyBlockHash
			if i < len(engineKeys) {
				ek = engineKeys[i]
			}
			return nil, fmt.Errorf("failed to resolve engine key %s: %w", ek, err)
		}
		rks := make([]BlockHash, 0, len(vals))
		for _, val := range vals {
			hash, err := strconv.ParseUint(val, 10, 64)
			if err != nil {
				return nil, fmt.Errorf("invalid hash format: %s", val)
			}
			rks = append(rks, BlockHash(hash))
		}
		groups[i] = trimInteriorMark(rks)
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
		return EmptyBlockHash, fmt.Errorf("engine key not found: %s", engineKey.String())
	}

	hash, err := strconv.ParseUint(vals[0], 10, 64)
	if err != nil {
		return EmptyBlockHash, fmt.Errorf("invalid hash format: %s", vals[0])
	}
	if BlockHash(hash) == EmptyBlockHash {
		return EmptyBlockHash, fmt.Errorf("engine key %s ends inside a canonical block", engineKey.String())
	}
	return BlockHash(hash), nil
}

func redisEngineKey(engineKey BlockHash) string {
	return "engine:" + engineKey.String()
}

// Clear removes every hash field for the pod across all request-key hashes and
// device tiers. Each field is a JSON-encoded PodEntry, so matching decodes the
// field and compares PodIdentifier — catching every tier, group, and speculative
// variant. It pages the keyspace with SCAN (skipping non-hash keys) and HDELs
// the pod's fields. O(keyspace), but Clear is rare and
// off the Lookup/Add hot path. Because it deletes from the shared store, it is
// correct for multi-replica deployments with no cross-process coordination.
func (r *RedisIndex) Clear(ctx context.Context, podIdentifier string) error {
	logger := log.FromContext(ctx).WithName("kvblock.RedisIndex.Clear")

	const scanBatch int64 = 1024
	removed := 0
	var cursor uint64
	for {
		keys, next, err := r.RedisClient.ScanType(ctx, cursor, "*", scanBatch, "hash").Result()
		if err != nil {
			return fmt.Errorf("clear scan failed: %w", err)
		}
		for _, key := range keys {
			fields, err := r.RedisClient.HKeys(ctx, key).Result()
			if err != nil {
				return fmt.Errorf("clear hkeys failed for %s: %w", key, err)
			}

			var stale []string
			for _, field := range fields {
				if entry, ok := decodeRedisPodField(field, ""); ok && entry.PodIdentifier == podIdentifier {
					stale = append(stale, field)
				}
			}
			if len(stale) == 0 {
				continue
			}

			if err := r.RedisClient.HDel(ctx, key, stale...).Err(); err != nil {
				return fmt.Errorf("clear hdel failed for %s: %w", key, err)
			}
			removed += len(stale)
		}

		if cursor = next; cursor == 0 {
			break
		}
	}

	logger.Info("cleared pod from index", "pod", podIdentifier, "removed", removed)
	return nil
}
