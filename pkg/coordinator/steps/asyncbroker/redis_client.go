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
	"errors"
	"fmt"
	"slices"
	"strings"

	"github.com/redis/go-redis/v9"
)

const (
	redisModeStandalone = "standalone"
	redisModeCluster    = "cluster"
	redisModeSentinel   = "sentinel"
)

// normalizeRedisURL rewrites valkey:// and valkeys:// URL schemes to redis://
// and rediss:// so go-redis's ParseURL accepts native Valkey URLs.
func normalizeRedisURL(rawURL string) string {
	lower := strings.ToLower(rawURL)
	switch {
	case strings.HasPrefix(lower, "valkeys://"):
		return "rediss://" + rawURL[len("valkeys://"):]
	case strings.HasPrefix(lower, "valkey://"):
		return "redis://" + rawURL[len("valkey://"):]
	default:
		return rawURL
	}
}

func normalizeRedisMode(mode string) string {
	if mode == "" {
		return redisModeStandalone
	}
	return strings.ToLower(strings.TrimSpace(mode))
}

func validateRedisTopology(prefix, rawURL, mode string, addrs []string, masterName string) error {
	m := normalizeRedisMode(mode)
	switch m {
	case redisModeStandalone:
		if len(addrs) > 0 {
			return fmt.Errorf("%sredis_addrs is only valid with redis_mode cluster or sentinel", prefix)
		}
		if masterName != "" {
			return fmt.Errorf("%sredis_master_name is only valid with redis_mode sentinel", prefix)
		}
	case redisModeCluster:
		if masterName != "" {
			return fmt.Errorf("%sredis_master_name is only valid with redis_mode sentinel", prefix)
		}
	case redisModeSentinel:
		if strings.TrimSpace(masterName) == "" {
			return fmt.Errorf("%sredis_master_name is required when redis_mode is sentinel", prefix)
		}
	default:
		return fmt.Errorf("%sredis_mode must be standalone, cluster, or sentinel, got %q", prefix, mode)
	}
	for i, a := range addrs {
		if strings.TrimSpace(a) == "" {
			return fmt.Errorf("%sredis_addrs[%d] must not be empty", prefix, i)
		}
	}
	if rawURL != "" {
		opts, err := redis.ParseURL(normalizeRedisURL(rawURL))
		if err != nil {
			return fmt.Errorf("%sredis_url: %w", prefix, err)
		}
		if opts.Network == "unix" && m != redisModeStandalone {
			return fmt.Errorf("%sredis_url: unix socket URLs are only supported with redis_mode standalone", prefix)
		}
		if m == redisModeCluster && opts.DB != 0 {
			return fmt.Errorf("%sredis_url: non-zero Redis DB (%d) is not supported with redis_mode cluster", prefix, opts.DB)
		}
	}
	return nil
}

// collectRedisAddrs merges the primary address parsed from rawURL with any
// additional seed/sentinel addresses, deduplicated and preserving order.
func collectRedisAddrs(primaryAddr string, extra []string) []string {
	seen := make(map[string]struct{}, len(extra))
	out := make([]string, 0, len(extra))
	if primaryAddr != "" {
		seen[primaryAddr] = struct{}{}
		out = append(out, primaryAddr)
	}
	for _, a := range extra {
		a = strings.TrimSpace(a)
		if a == "" {
			continue
		}
		if _, ok := seen[a]; ok {
			continue
		}
		seen[a] = struct{}{}
		out = append(out, a)
	}
	return out
}

// newRedisUniversalClient builds a standalone, cluster, or sentinel go-redis
// UniversalClient from a Redis or Valkey URL plus optional topology fields.
// Returns the client and its configured DB index (always 0 in cluster mode).
func newRedisUniversalClient(rawURL, mode string, extraAddrs []string, masterName string, contextTimeout bool) (redis.UniversalClient, int, error) {
	opts, err := redis.ParseURL(normalizeRedisURL(rawURL))
	if err != nil {
		return nil, 0, err
	}
	if contextTimeout {
		opts.ContextTimeoutEnabled = true
	}

	m := normalizeRedisMode(mode)
	if opts.Network == "unix" && m != redisModeStandalone {
		return nil, 0, errors.New("unix socket URLs are only supported with redis_mode standalone")
	}
	if m == redisModeCluster && opts.DB != 0 {
		return nil, 0, fmt.Errorf("non-zero Redis DB (%d) is not supported with redis_mode cluster", opts.DB)
	}

	if m == redisModeStandalone {
		return redis.NewClient(opts), opts.DB, nil
	}

	addrs := collectRedisAddrs(opts.Addr, extraAddrs)
	uopts := &redis.UniversalOptions{
		Addrs:                 addrs,
		ClientName:            opts.ClientName,
		DB:                    opts.DB,
		Protocol:              opts.Protocol,
		Username:              opts.Username,
		Password:              opts.Password,
		MaxRetries:            opts.MaxRetries,
		MinRetryBackoff:       opts.MinRetryBackoff,
		MaxRetryBackoff:       opts.MaxRetryBackoff,
		DialTimeout:           opts.DialTimeout,
		ReadTimeout:           opts.ReadTimeout,
		WriteTimeout:          opts.WriteTimeout,
		ContextTimeoutEnabled: opts.ContextTimeoutEnabled,
		PoolFIFO:              opts.PoolFIFO,
		PoolSize:              opts.PoolSize,
		MaxConcurrentDials:    opts.MaxConcurrentDials,
		PoolTimeout:           opts.PoolTimeout,
		MinIdleConns:          opts.MinIdleConns,
		MaxIdleConns:          opts.MaxIdleConns,
		MaxActiveConns:        opts.MaxActiveConns,
		ConnMaxIdleTime:       opts.ConnMaxIdleTime,
		ConnMaxLifetime:       opts.ConnMaxLifetime,
		ConnMaxLifetimeJitter: opts.ConnMaxLifetimeJitter,
		TLSConfig:             opts.TLSConfig,
	}
	switch m {
	case redisModeCluster:
		if len(addrs) == 0 {
			return nil, 0, errors.New("cluster mode requires at least one address")
		}
		uopts.DB = 0
		uopts.IsClusterMode = true
		return redis.NewUniversalClient(uopts), 0, nil
	case redisModeSentinel:
		if len(addrs) == 0 {
			return nil, 0, errors.New("sentinel mode requires at least one sentinel address")
		}
		trimmedMaster := strings.TrimSpace(masterName)
		if trimmedMaster == "" {
			return nil, 0, errors.New("sentinel mode requires a non-empty redis_master_name")
		}
		uopts.MasterName = trimmedMaster
		return redis.NewUniversalClient(uopts), opts.DB, nil
	default:
		return nil, 0, fmt.Errorf("unsupported redis_mode %q", mode)
	}
}

// redisEndpointKeys returns one normalized "<lower-addr>/<db>" (or
// "<lower-addr>/<db>/<master>" for sentinel) key per configured endpoint
// address so validation detects when primary and shadow brokers share the same
// database (including partial cluster seed overlap or mixed redis:// and
// valkey:// schemes).
func redisEndpointKeys(rawURL, mode string, extraAddrs []string, masterName string) ([]string, error) {
	opts, err := redis.ParseURL(normalizeRedisURL(rawURL))
	if err != nil {
		return nil, err
	}
	m := normalizeRedisMode(mode)
	addrs := collectRedisAddrs(strings.ToLower(opts.Addr), nil)
	for _, a := range extraAddrs {
		if a = strings.ToLower(strings.TrimSpace(a)); a != "" {
			addrs = append(addrs, a)
		}
	}
	slices.Sort(addrs)
	addrs = slices.Compact(addrs)
	db := opts.DB
	if m == redisModeCluster {
		db = 0
	}
	trimmedMaster := strings.TrimSpace(masterName)
	keys := make([]string, 0, len(addrs))
	for _, a := range addrs {
		if trimmedMaster != "" {
			keys = append(keys, fmt.Sprintf("%s/%d/%s", a, db, trimmedMaster))
		} else {
			keys = append(keys, fmt.Sprintf("%s/%d", a, db))
		}
	}
	return keys, nil
}

func isClusterClient(rdb redis.UniversalClient) bool {
	_, ok := rdb.(*redis.ClusterClient)
	return ok
}

// hasClusterHashTag reports whether key already contains a non-empty Redis
// Cluster hash tag ({...}). When true, companion keys that preserve key's
// prefix/content before any other braces automatically hash to the same slot.
func hasClusterHashTag(key string) bool {
	open := strings.IndexByte(key, '{')
	if open < 0 {
		return false
	}
	return strings.IndexByte(key[open+1:], '}') > 0
}

// validateClusterSlotKey rejects keys containing '}' without a valid non-empty
// {...} hash tag. Wrapping such keys in "{<key>}" for companion cluster keys
// (ready lists, quota call guards) would terminate the hash tag early at the
// embedded '}' and hash to a different slot (CROSSSLOT).
func validateClusterSlotKey(field, key string) error {
	if !hasClusterHashTag(key) && strings.IndexByte(key, '}') >= 0 {
		return fmt.Errorf("%s: key %q contains '}' without a valid Redis Cluster {...} hash tag", field, key)
	}
	return nil
}
