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

package redis

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"os"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/cespare/xxhash/v2"
	"github.com/google/uuid"
	goredis "github.com/redis/go-redis/v9"
	ctrl "sigs.k8s.io/controller-runtime"

	"github.com/llm-d/llm-d-router/pkg/common/clamp"
	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/cross_plugin/internal/crossreplica"
)

const (
	RedisSyncerType        = "redis-syncer"
	defaultAddress         = "localhost:6379"
	defaultCoordinationTTL = 180 * time.Second
	batchSize              = 100
	batchConcurrency       = 8

	// drainingPrefix names the hash field a replica writes once it is draining.
	// A draining replica still publishes its in-flight load so peers see it
	// finish, but it takes no new requests, so peers must stop dividing a
	// budget by it.
	drainingPrefix = "draining:"
	drainingValue  = "1"
)

var _ fwkdl.CrossReplicaSyncer = (*RedisSyncer)(nil)
var _ fwkdl.CrossReplicaBatchSyncer = (*RedisSyncer)(nil)
var _ fwkdl.CrossReplicaPeerReader = (*RedisSyncer)(nil)
var _ fwkdl.ReplicaCounter = (*RedisSyncer)(nil)
var _ fwkplugin.Drainer = (*RedisSyncer)(nil)

type redisConfig struct {
	Address           string `json:"address"`
	Password          string `json:"password"`
	PasswordEnv       string `json:"passwordEnv"`
	PasswordFile      string `json:"passwordFile"`
	DB                int    `json:"db"`
	StateTTL          string `json:"stateTTL"`
	CoordinationTTL   string `json:"coordinationTTL"`
	WindowReplication string `json:"windowReplication"`
	MaxBytesPerSecond int64  `json:"maxBytesPerSecond"`
}

// RedisSyncer is a CrossReplicaSyncer backed by Redis for cross-replica
// state sharing. Set prepares each endpoint's peer aggregate, and Get combines
// it with the live local value. Only a successful Set replaces the aggregate, so
// while Redis is unreachable the last known peer state keeps counting.
type RedisSyncer struct {
	typedName fwkplugin.TypedName
	replicaID string
	client    *goredis.Client
	// draining stops this replica counting toward peers' ActiveReplicas once
	// shutdown starts. See StartDrain.
	draining        atomic.Bool
	stateTTL        time.Duration
	coordinationTTL time.Duration
	cache sync.Map
	// published holds the hash keys of the single-owner values this replica
	// wrote and has not removed yet.
	published sync.Map
	replicas  replicaCounts
	// incremental publishes SequencedValues as streams instead of whole values.
	incremental bool
	// cursors maps a hash key to the streamCursor of this replica's stream.
	cursors       sync.Map
	epochs        atomic.Uint64
	batchOffset   atomic.Uint64
	publishBudget *byteBudget
	readBudget    *byteBudget
	now           func() time.Time
}

type aggregateCacheEntry struct {
	value   any // nil when peers == 0
	peers   int
	version uint64
	// streams holds the windows rebuilt from peers that publish streams.
	streams map[string]*streamPeer
	// legacyVersion hashes the raw whole-value peer fields in the hash so
	// unchanged full-mode peers skip decoding and updates are detected.
	legacyVersion uint64
	legacyValues  []any
}

func parseTTL(name, raw string, defaultValue time.Duration) (time.Duration, error) {
	if raw == "" {
		return defaultValue, nil
	}
	ttl, err := time.ParseDuration(raw)
	if err != nil {
		return 0, fmt.Errorf("redis-syncer: invalid %s %q: %w", name, raw, err)
	}
	if ttl < crossreplica.MinimumDuration {
		return 0, fmt.Errorf("redis-syncer: %s must be at least %s, got %s", name, crossreplica.MinimumDuration, ttl)
	}
	return ttl, nil
}

func resolvePassword(cfg redisConfig) (string, error) {
	if cfg.Password != "" {
		return "", errors.New("redis-syncer: password must use passwordEnv or passwordFile")
	}
	if cfg.PasswordEnv != "" && cfg.PasswordFile != "" {
		return "", errors.New("redis-syncer: passwordEnv and passwordFile are mutually exclusive")
	}
	if cfg.PasswordEnv != "" {
		password, ok := os.LookupEnv(cfg.PasswordEnv)
		if !ok {
			return "", fmt.Errorf("redis-syncer: password environment variable %q is not set", cfg.PasswordEnv)
		}
		return password, nil
	}
	if cfg.PasswordFile != "" {
		password, err := os.ReadFile(cfg.PasswordFile)
		if err != nil {
			return "", fmt.Errorf("redis-syncer: read password file %q: %w", cfg.PasswordFile, err)
		}
		return strings.TrimRight(string(password), "\r\n"), nil
	}
	return "", nil
}

func RedisSyncerFactory(name string, params *json.Decoder, handle fwkplugin.Handle) (fwkplugin.Plugin, error) {
	var cfg redisConfig
	if params != nil {
		params.DisallowUnknownFields()
		if err := params.Decode(&cfg); err != nil {
			return nil, fmt.Errorf("redis-syncer: invalid parameters: %w", err)
		}
	}
	if cfg.Address == "" {
		cfg.Address = defaultAddress
	}

	stateTTL, err := parseTTL("stateTTL", cfg.StateTTL, crossreplica.DefaultStateTTL)
	if err != nil {
		return nil, err
	}
	coordinationTTL, err := parseTTL("coordinationTTL", cfg.CoordinationTTL, defaultCoordinationTTL)
	if err != nil {
		return nil, err
	}
	password, err := resolvePassword(cfg)
	if err != nil {
		return nil, err
	}
	var incremental bool
	switch cfg.WindowReplication {
	case "", windowReplicationFull:
	case windowReplicationIncremental:
		incremental = true
	default:
		return nil, fmt.Errorf("redis-syncer: windowReplication %q must be one of %s|%s", cfg.WindowReplication, windowReplicationFull, windowReplicationIncremental)
	}
	if cfg.MaxBytesPerSecond < 0 {
		return nil, fmt.Errorf("redis-syncer: maxBytesPerSecond must be positive, got %d", cfg.MaxBytesPerSecond)
	}
	if cfg.MaxBytesPerSecond == 0 {
		cfg.MaxBytesPerSecond = defaultMaxBytesPerSecond
	}
	if handle != nil && handle.Metrics() != nil {
		if err := registerMetrics(handle.Metrics()); err != nil {
			return nil, err
		}
	}
	hostname, _ := os.Hostname()
	if hostname == "" {
		hostname = "unknown"
	}
	replicaID := hostname + "-" + uuid.NewString()

	client := goredis.NewClient(&goredis.Options{
		Addr:                  cfg.Address,
		Password:              password,
		DB:                    cfg.DB,
		ContextTimeoutEnabled: true,
	})
	if handle != nil && handle.Context() != nil {
		context.AfterFunc(handle.Context(), func() { _ = client.Close() })
	}

	return &RedisSyncer{
		typedName:       fwkplugin.TypedName{Type: RedisSyncerType, Name: name},
		replicaID:       replicaID,
		client:          client,
		stateTTL:        stateTTL,
		coordinationTTL: coordinationTTL,
		incremental:     incremental,
		publishBudget:   newByteBudget(cfg.MaxBytesPerSecond),
		readBudget:      newByteBudget(cfg.MaxBytesPerSecond),
		now:             time.Now,
	}, nil
}

func (s *RedisSyncer) currentTime() time.Time {
	if s.now != nil {
		return s.now()
	}
	return time.Now()
}

func (s *RedisSyncer) TypedName() fwkplugin.TypedName {
	return s.typedName
}

func (s *RedisSyncer) hashKey(key fwkdl.StateKey, endpointID string) string {
	return string(key) + ":" + endpointID
}

// coordKey namespaces request-level values away from endpoint hashes.
func (s *RedisSyncer) coordKey(key fwkdl.StateKey, id string) string {
	return "coord:" + string(key) + ":" + id
}

// set publishes this replica's value and prepares the peer aggregate returned
// by get.
func (s *RedisSyncer) set(ctx context.Context, key fwkdl.StateKey, endpointID string, value any, aggregate func([]any) any, ttl time.Duration) error {
	logger := ctrl.LoggerFrom(ctx)

	data, err := crossreplica.EncodeValue(value)
	if err != nil {
		return fmt.Errorf("redis-syncer: encode: %w", err)
	}

	hashKey := s.hashKey(key, endpointID)
	pipe := s.client.TxPipeline()
	pipe.HSet(ctx, hashKey, s.replicaID, data)
	pipe.HPExpire(ctx, hashKey, ttl, s.replicaID)
	extendKeyExpiry(ctx, pipe, hashKey, ttl)
	s.drainCommands(ctx, pipe, hashKey, ttl)
	result := pipe.HGetAll(ctx, hashKey)
	if _, err := pipe.Exec(ctx); err != nil {
		return fmt.Errorf("redis-syncer: set and get aggregate; Redis 7.4+ or Valkey 9.0+ with HPEXPIRE is required: %w", err)
	}

	raw, err := result.Result()
	if err != nil {
		return fmt.Errorf("redis-syncer: hgetall: %w", err)
	}
	s.observeReplicas(hashKey, raw)
	peerCount := s.cachePeerAggregate(ctx, hashKey, value, raw, aggregate)

	if v := logger.V(logutil.DEBUG); v.Enabled() {
		v.Info("redis-syncer: Set", "key", string(key), "endpoint", endpointID, "replica", s.replicaID, "numReplicas", peerCount+1)
	}
	return nil
}

// cachePeerAggregate replaces the cached peer aggregate for hashKey. When no
// peer raw value changed since the last call, it keeps the cached entry and
// decodes nothing.
func (s *RedisSyncer) cachePeerAggregate(ctx context.Context, hashKey string, value any, raw map[string]string, aggregate func([]any) any) int {
	logger := ctrl.LoggerFrom(ctx)
	fields := slices.Sorted(maps.Keys(raw))
	version := s.peerVersion(fields, raw)
	if cached, ok := s.cache.Load(hashKey); ok && cached.(*aggregateCacheEntry).version == version {
		return cached.(*aggregateCacheEntry).peers
	}

	remoteValues := make([]any, 0, len(raw))
	for _, field := range fields {
		if field == s.replicaID || strings.HasPrefix(field, drainingPrefix) {
			continue
		}
		encoded := raw[field]
		remoteValue, err := crossreplica.DecodeValue([]byte(encoded), value)
		if err != nil {
			if v := logger.V(logutil.DEBUG); v.Enabled() {
				v.Info("redis-syncer: decode error", "field", field, "error", err)
			}
			continue
		}
		remoteValues = append(remoteValues, remoteValue)
	}

	entry := &aggregateCacheEntry{peers: len(remoteValues), version: version}
	if len(remoteValues) > 0 {
		entry.value = aggregate(remoteValues)
	}
	s.cache.Store(hashKey, entry)
	return len(remoteValues)
}

// peerVersion hashes the sorted (field, raw) pairs of every peer field. Each
// part is length-prefixed so that different pairs cannot hash the same bytes.
// raw is the encoded value, so a value whose encoding is not deterministic,
// such as one with a map field of several entries, can get a new version when
// its replica publishes it unchanged. All peer values are then decoded and
// aggregated again.
func (s *RedisSyncer) peerVersion(sortedFields []string, raw map[string]string) uint64 {
	d := xxhash.New()
	var length [8]byte
	write := func(part string) {
		binary.LittleEndian.PutUint64(length[:], uint64(len(part)))
		_, _ = d.Write(length[:])
		_, _ = d.WriteString(part)
	}
	for _, field := range sortedFields {
		if field == s.replicaID || strings.HasPrefix(field, drainingPrefix) {
			continue
		}
		write(field)
		write(raw[field])
	}
	return d.Sum64()
}

// drainCommands writes and expires the draining marker, or nothing while the
// replica is not draining.
func (s *RedisSyncer) drainCommands(ctx context.Context, pipe goredis.Pipeliner, hashKey string, ttl time.Duration) []goredis.Cmder {
	if !s.draining.Load() {
		return nil
	}
	field := drainingPrefix + s.replicaID
	return []goredis.Cmder{
		pipe.HSet(ctx, hashKey, field, drainingValue),
		pipe.HPExpire(ctx, hashKey, ttl, field),
	}
}

// StartDrain implements fwkplugin.Drainer.
func (s *RedisSyncer) StartDrain() { s.draining.Store(true) }

func (s *RedisSyncer) Set(ctx context.Context, spec fwkdl.CrossReplicaSpec, endpointID string) error {
	if spec.Ownership == fwkdl.OwnershipSingleOwner {
		return s.setBatchChunk(ctx, spec, []string{endpointID})[endpointID]
	}
	value := spec.Read(endpointID)
	if _, ok := value.(fwkdl.SequencedValue); ok {
		read := func(string) any { return value }
		return s.publishChunk(ctx, spec.StateKey, spec.Aggregate, []string{endpointID}, read, s.ttl(spec), false)[endpointID]
	}
	return s.set(ctx, spec.StateKey, endpointID, value, spec.Aggregate, s.ttl(spec))
}

// ttl is the field and key expiry for spec. A spec can lengthen the syncer's
// TTL but not shorten it, so its fields never expire between refreshes.
func (s *RedisSyncer) ttl(spec fwkdl.CrossReplicaSpec) time.Duration {
	return max(spec.StateTTL, s.stateTTL)
}

// extendKeyExpiry sets the hash key expiry to ttl when the key has none and
// otherwise only extends it, so a replica with a shorter TTL never cuts the
// fields of a replica with a longer one. GT alone cannot set an expiry on a
// key without one, since Redis treats that as infinite. A replica that still
// sets the key expiry with a plain PEXPIRE can shorten it; a later call here
// extends it to at most that call's ttl.
func extendKeyExpiry(ctx context.Context, pipe goredis.Pipeliner, hashKey string, ttl time.Duration) []goredis.Cmder {
	return []goredis.Cmder{
		pipe.Do(ctx, "pexpire", hashKey, ttl.Milliseconds(), "nx"),
		pipe.Do(ctx, "pexpire", hashKey, ttl.Milliseconds(), "gt"),
	}
}

func (s *RedisSyncer) SetBatch(ctx context.Context, spec fwkdl.CrossReplicaSpec, endpointIDs []string, timeout time.Duration) map[string]error {
	defer observeSetBatch(spec.StateKey, time.Now())
	failures := make(map[string]error)
	if len(endpointIDs) == 0 {
		return failures
	}
	ordered := endpointIDs
	if len(endpointIDs) > 1 {
		offset := clamp.Int((s.batchOffset.Add(1) - 1) % clamp.Uint64(len(endpointIDs)))
		if offset > 0 {
			ordered = make([]string, len(endpointIDs))
			n := copy(ordered, endpointIDs[offset:])
			copy(ordered[n:], endpointIDs[:offset])
		}
	}
	slots := make(chan struct{}, batchConcurrency)
	var mu sync.Mutex
	var wg sync.WaitGroup
	remaining := ordered
dispatch:
	for start := 0; start < len(ordered); start += batchSize {
		if ctx.Err() != nil {
			break
		}
		select {
		case slots <- struct{}{}:
		case <-ctx.Done():
			break dispatch
		}
		end := min(start+batchSize, len(ordered))
		chunk := ordered[start:end]
		remaining = ordered[end:]
		wg.Go(func() {
			defer func() { <-slots }()
			chunkCtx, cancel := context.WithTimeout(ctx, timeout)
			defer cancel()
			errs := s.setBatchChunk(chunkCtx, spec, chunk)
			mu.Lock()
			maps.Copy(failures, errs)
			mu.Unlock()
		})
	}
	wg.Wait()
	if err := ctx.Err(); err != nil {
		for _, endpointID := range remaining {
			failures[endpointID] = err
		}
	}
	return failures
}

func (s *RedisSyncer) setBatchChunk(ctx context.Context, spec fwkdl.CrossReplicaSpec, chunk []string) map[string]error {
	read := func(endpointID string) any { return spec.Read(endpointID) }
	return s.publishChunk(ctx, spec.StateKey, spec.Aggregate, chunk, read, s.ttl(spec), spec.Ownership == fwkdl.OwnershipSingleOwner)
}

type publication struct {
	endpointID string
	hashKey    string
	value      any
	ttl        time.Duration
	removes    bool // the transaction removes this replica's field
	commands   []goredis.Cmder
	result     *goredis.MapStringStringCmd
	// stream is set when value is published as a stream.
	stream *streamPublication
}

func (s *RedisSyncer) publishChunk(ctx context.Context, key fwkdl.StateKey, aggregate func([]any) any, chunk []string, read func(string) any, ttl time.Duration, singleOwner bool) map[string]error {
	failures := make(map[string]error)
	if err := ctx.Err(); err != nil {
		for _, endpointID := range chunk {
			failures[endpointID] = err
		}
		return failures
	}
	logger := ctrl.LoggerFrom(ctx)

	pipe := s.client.TxPipeline()
	publications := make([]*publication, 0, len(chunk))
	var emptyValue any
	for _, endpointID := range chunk {
		value := read(endpointID)
		pub := &publication{endpointID: endpointID, hashKey: s.hashKey(key, endpointID), value: value, ttl: ttl}
		if value == nil && singleOwner {
			// No local value: remove the one published before, take the type of
			// the peers' values from an empty aggregate, and read them below.
			if emptyValue == nil {
				emptyValue = aggregate(nil)
			}
			pub.value = emptyValue
			if _, pub.removes = s.published.Load(pub.hashKey); pub.removes {
				pub.commands = append(pub.commands, pipe.HDel(ctx, pub.hashKey, s.replicaID))
			}
		} else if sequenced, ok := value.(fwkdl.SequencedValue); ok && s.incremental {
			pub.stream, pub.commands = s.queueStream(ctx, pipe, key, pub.hashKey, sequenced, ttl)
		} else {
			data, err := crossreplica.EncodeValue(value)
			if err != nil {
				failures[endpointID] = fmt.Errorf("redis-syncer: encode: %w", err)
				continue
			}
			if singleOwner {
				// Before Exec, because a failed Exec may have written the field.
				s.published.Store(pub.hashKey, struct{}{})
			}
			pub.commands = []goredis.Cmder{
				pipe.HSet(ctx, pub.hashKey, s.replicaID, data),
				pipe.HPExpire(ctx, pub.hashKey, ttl, s.replicaID),
			}
			pub.commands = append(pub.commands, extendKeyExpiry(ctx, pipe, pub.hashKey, ttl)...)
			pub.commands = append(pub.commands, s.drainCommands(ctx, pipe, pub.hashKey, ttl)...)
		}
		pub.result = pipe.HGetAll(ctx, pub.hashKey)
		pub.commands = append(pub.commands, pub.result)
		publications = append(publications, pub)
	}
	if len(publications) == 0 {
		return failures
	}
	commands, execErr := pipe.Exec(ctx)
	if execFailedWholeChunk(execErr, commands) {
		for _, pub := range publications {
			if pub.stream != nil {
				s.unknownStreamOutcome(pub)
			}
			failures[pub.endpointID] = fmt.Errorf("redis-syncer: set and get aggregate; Redis 7.4+ or Valkey 9.0+ with HPEXPIRE is required: %w", execErr)
		}
		return failures
	}
	var reads []*publication
	var missingMarkers []*publication
	for _, pub := range publications {
		var err error
		for _, cmd := range pub.commands {
			if cmd.Err() != nil {
				err = cmd.Err()
				break
			}
		}
		if pub.stream != nil {
			s.finishStream(ctx, key, pub, err)
		}
		if err != nil {
			failures[pub.endpointID] = fmt.Errorf("redis-syncer: set and get aggregate; Redis 7.4+ or Valkey 9.0+ with HPEXPIRE is required: %w", err)
			continue
		}
		if pub.removes {
			s.published.Delete(pub.hashKey)
		}
		// One field per hash says nothing about how many replicas are live.
		if !singleOwner {
			s.observeReplicas(pub.hashKey, pub.result.Val())
		}
		if pub.stream != nil && s.needsMarkerRestore(pub) {
			missingMarkers = append(missingMarkers, pub)
		}
		if s.readsStreams(pub) {
			reads = append(reads, pub)
			continue
		}
		peerCount := s.cachePeerAggregate(ctx, pub.hashKey, pub.value, pub.result.Val(), aggregate)
		if v := logger.V(logutil.DEBUG); v.Enabled() {
			v.Info("redis-syncer: Set", "key", string(key), "endpoint", pub.endpointID, "replica", s.replicaID, "numReplicas", peerCount+1)
		}
	}
	if len(missingMarkers) > 0 {
		s.ensureMarkers(ctx, missingMarkers)
	}
	if len(reads) > 0 {
		s.readStreams(ctx, key, aggregate, reads)
	}
	return failures
}

// execFailedWholeChunk reports whether a TxPipeline Exec error means every
// command in the transaction failed. go-redis returns the first command error
// from Exec: when that error is a Redis error attached to one command (for
// example WRONGTYPE on one key), the other commands still ran and only that
// endpoint failed. EXECABORT, transport errors, context errors, and Redis
// errors attached to no command mean the transaction did not run or its
// outcome is unknown, so the whole chunk fails and caches stay.
func execFailedWholeChunk(execErr error, cmds []goredis.Cmder) bool {
	if execErr == nil {
		return false
	}
	var redisErr goredis.Error
	if !errors.As(execErr, &redisErr) || goredis.HasErrorPrefix(execErr, "EXECABORT") {
		return true
	}
	return !slices.ContainsFunc(cmds, func(cmd goredis.Cmder) bool {
		return errors.Is(cmd.Err(), execErr)
	})
}

// get combines the live local value with the peer aggregate prepared by set.
func (s *RedisSyncer) get(_ context.Context, key fwkdl.StateKey, endpointID string, local any, aggregate func([]any) any) any {
	hashKey := s.hashKey(key, endpointID)
	cached, ok := s.cache.Load(hashKey)
	if !ok || cached.(*aggregateCacheEntry).peers == 0 {
		return local
	}
	if local == nil {
		return cached.(*aggregateCacheEntry).value
	}
	return aggregate([]any{local, cached.(*aggregateCacheEntry).value})
}

// PeerSnapshot implements fwkdl.CrossReplicaPeerReader. Each successful Set or
// SetBatch refreshes the snapshot from the HGETALL it ran; a failed one keeps
// the previous snapshot. ok is false before the first successful Set or
// SetBatch for endpointID and after Delete.
func (s *RedisSyncer) PeerSnapshot(spec fwkdl.CrossReplicaSpec, endpointID string) (any, uint64, bool) {
	cached, ok := s.cache.Load(s.hashKey(spec.StateKey, endpointID))
	if !ok {
		return nil, 0, false
	}
	entry := cached.(*aggregateCacheEntry)
	if entry.peers == 0 {
		return spec.Aggregate(nil), entry.version, true
	}
	return entry.value, entry.version, true
}

func (s *RedisSyncer) Get(ctx context.Context, spec fwkdl.CrossReplicaSpec, endpointID string) (any, bool, error) {
	value := s.get(ctx, spec.StateKey, endpointID, spec.Read(endpointID), spec.Aggregate)
	return value, value != nil, nil
}

func (s *RedisSyncer) delete(ctx context.Context, key fwkdl.StateKey, endpointID string) error {
	hashKey := s.hashKey(key, endpointID)
	s.cache.Delete(hashKey)
	s.published.Delete(hashKey)
	if !s.incremental {
		if s.draining.Load() {
			return s.client.HDel(ctx, hashKey, s.replicaID, drainingPrefix+s.replicaID).Err()
		}
		return s.client.HDel(ctx, hashKey, s.replicaID).Err()
	}
	s.cursors.Delete(hashKey)
	pipe := s.client.Pipeline()
	fields := []string{s.replicaID, markerField(s.replicaID)}
	if s.draining.Load() {
		fields = append(fields, drainingPrefix+s.replicaID)
	}
	hdel := pipe.HDel(ctx, hashKey, fields...)
	pipe.Del(ctx, s.streamKey(hashKey, s.replicaID))
	if _, err := pipe.Exec(ctx); err != nil {
		return err
	}
	return hdel.Err()
}

func (s *RedisSyncer) Delete(ctx context.Context, key fwkdl.StateKey, endpointID string) error {
	return s.delete(ctx, key, endpointID)
}

// GetOrSet atomically returns the existing request-level value or stores candidate.
// The operation requires Redis 7.0 or newer for SET NX GET support.
func (s *RedisSyncer) GetOrSet(ctx context.Context, key fwkdl.StateKey, id string, candidate any) (any, bool, error) {
	if candidate == nil {
		return nil, false, errors.New("redis-syncer: getorset candidate must not be nil")
	}

	data, err := crossreplica.EncodeValue(candidate)
	if err != nil {
		return nil, false, fmt.Errorf("redis-syncer: getorset encode: %w", err)
	}

	stored, err := s.client.SetArgs(ctx, s.coordKey(key, id), data, goredis.SetArgs{
		Mode: "NX",
		Get:  true,
		TTL:  s.coordinationTTL,
	}).Result()
	if errors.Is(err, goredis.Nil) {
		return candidate, false, nil
	}
	if err != nil {
		return nil, false, fmt.Errorf("redis-syncer: getorset: %w", err)
	}

	actual, err := crossreplica.DecodeValue([]byte(stored), candidate)
	if err != nil {
		return nil, false, fmt.Errorf("redis-syncer: getorset decode: %w", err)
	}
	return actual, true, nil
}
