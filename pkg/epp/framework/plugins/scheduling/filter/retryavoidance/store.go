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

package retryavoidance

import (
	"slices"
	"sync"
	"sync/atomic"
	"time"

	"github.com/jellydator/ttlcache/v3"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
)

// endpointRef identifies the endpoint an attempt ran on, by ID, address and
// rank. The address is kept with the ID so that an endpoint recreated under the
// same ID at another address, such as a restarted pod, is not excluded for its
// predecessor's failures. Data-parallel ranks share one address, so the rank is
// part of the identity too.
type endpointRef struct {
	id   fwkdl.ID
	ip   string
	port string
	rank int
}

func refOf(md *fwkdl.EndpointMetadata) (endpointRef, bool) {
	if md == nil {
		return endpointRef{}, false
	}
	return endpointRef{id: md.ID, ip: md.GetIPAddress(), port: md.GetPort(), rank: md.GetRankIndex()}, true
}

// matches reports whether the candidate is the endpoint the reference names.
func (r endpointRef) matches(md *fwkdl.EndpointMetadata) bool {
	return md != nil && md.ID == r.id && md.GetIPAddress() == r.ip && md.GetPort() == r.port && md.GetRankIndex() == r.rank
}

// record is the failure history of one retry key. A record is never mutated
// after it is stored, so readers can use it without the store's lock.
type record struct {
	// endpoints are the distinct endpoints on which an attempt of the key
	// failed, oldest first.
	endpoints []endpointRef
	// exhausted is set once attempts of the key failed on more than
	// maxExcludedEndpoints endpoints. The key then excludes nothing.
	exhausted bool
}

// failureStore holds the failure records of retry keys, each for ttl after its
// latest failure, and at most maxKeys of them. When full, the least recently
// used key is dropped. Expired records are never returned, and pruneExpired
// frees their memory.
type failureStore struct {
	maxExcluded int
	// mu serializes the read-modify-write of recordFailure and prune. Reads
	// use the cache's own lock.
	mu    sync.Mutex
	cache *ttlcache.Cache[string, record]
	// Expiry can leave this true until pruning. A false value must never
	// hide a recorded failure, so all updates are serialized under mu.
	nonempty atomic.Bool
}

func newFailureStore(ttl time.Duration, maxKeys, maxExcluded int) *failureStore {
	return &failureStore{
		maxExcluded: maxExcluded,
		cache: ttlcache.New(
			ttlcache.WithTTL[string, record](ttl),
			ttlcache.WithCapacity[string, record](uint64(maxKeys)), //#nosec G115 -- maxKeys is validated to be at least 1
			ttlcache.WithDisableTouchOnHit[string, record](),
		),
	}
}

func (s *failureStore) hasEntries() bool {
	return s.nonempty.Load()
}

// recordFailure adds the endpoint to the key's failed endpoints and restarts
// the key's TTL. A key that is already exhausted keeps its expiry, so it
// excludes again once ttl has passed since it was exhausted. It reports
// whether this failure exhausted the key.
func (s *failureStore) recordFailure(key string, ref endpointRef) (exhaustedNow bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	var rec record
	if item := s.cache.Get(key); item != nil {
		rec = item.Value()
	}
	switch {
	case rec.exhausted:
		return false
	case slices.Contains(rec.endpoints, ref):
	case len(rec.endpoints) >= s.maxExcluded:
		rec = record{exhausted: true}
		exhaustedNow = true
	default:
		rec = record{endpoints: append(slices.Clone(rec.endpoints), ref)}
	}
	s.cache.Set(key, rec, ttlcache.DefaultTTL)
	s.nonempty.Store(true)
	return exhaustedNow
}

// excluded returns the endpoints the key's earlier attempts failed on, or nil
// when the key has no record or is exhausted. The returned slice must not be
// modified. A key without a record, the common case, is answered under the
// cache's read lock.
func (s *failureStore) excluded(key string) []endpointRef {
	if !s.cache.Has(key) {
		return nil
	}
	item := s.cache.Get(key)
	if item == nil {
		return nil
	}
	rec := item.Value()
	if rec.exhausted {
		return nil
	}
	return rec.endpoints
}

// exhausted reports whether attempts of the key failed on more than
// maxExcluded endpoints.
func (s *failureStore) exhausted(key string) bool {
	if !s.cache.Has(key) {
		return false
	}
	item := s.cache.Get(key)
	return item != nil && item.Value().exhausted
}

// prune drops the failed endpoints that are no longer in the pool, and the
// records left with none. A record keeps its remaining TTL.
func (s *failureStore) prune(active []fwkdl.ID) {
	if !s.hasEntries() {
		return
	}
	keep := make(map[fwkdl.ID]struct{}, len(active))
	for _, id := range active {
		keep[id] = struct{}{}
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	for key, item := range s.cache.Items() {
		rec := item.Value()
		if rec.exhausted {
			continue
		}
		stale := func(ref endpointRef) bool {
			_, ok := keep[ref.id]
			return !ok
		}
		if !slices.ContainsFunc(rec.endpoints, stale) {
			continue
		}
		kept := slices.DeleteFunc(slices.Clone(rec.endpoints), stale)
		// The cache stamps expiry with the wall clock, so the remaining TTL is
		// measured against it.
		remaining := time.Until(item.ExpiresAt())
		if len(kept) == 0 || remaining <= 0 {
			s.cache.Delete(key)
			continue
		}
		s.cache.Set(key, record{endpoints: kept}, remaining)
	}
	s.nonempty.Store(s.cache.Len() != 0)
}

// pruneExpired frees the memory of expired records.
func (s *failureStore) pruneExpired() {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.cache.DeleteExpired()
	s.nonempty.Store(s.cache.Len() != 0)
}
