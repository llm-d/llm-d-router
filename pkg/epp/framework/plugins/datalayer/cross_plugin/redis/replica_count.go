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
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// replicaObservation is the live replica count one hash held when it was last
// read, and when that read happened.
type replicaObservation struct {
	count int64
	at    time.Time
	// extended is set when the hash's fields outlive stateTTL, so a crashed
	// peer stays in count until its field expires.
	extended bool
}

// replicaCounts tracks the live replica count across the hashes this replica
// reads. See observeReplicas.
type replicaCounts struct {
	// active is the count ActiveReplicas reports.
	active atomic.Int64

	mu sync.Mutex
	// seen is the last observation of each hash, keyed by hash key.
	seen map[string]replicaObservation
	// live is the newest observation supporting active.
	live replicaObservation
}

// observeReplicas records how many replicas a successful HGETALL of one hash
// found, this replica included. Every value field holds one replica's state and
// expires ttl after that replica last published it. A peer with a draining
// marker is not counted: it still publishes in-flight load but takes no new
// requests.
//
// The reported count is the largest across the hashes read within stateTTL: a
// read can see a peer's field expire in one hash before another, and the
// largest count keeps the divisor from dropping before the rest agree. An
// observation older than stateTTL is dropped the next time the count is
// derived, so a hash this replica no longer publishes does not keep its peers
// counted.
//
// A hash whose ttl is longer than stateTTL keeps the field of a crashed peer
// for that time. It counts only while no hash with stateTTL fields was read
// within stateTTL.
func (s *RedisSyncer) observeReplicas(hashKey string, raw map[string]string, ttl time.Duration) {
	s.observeReplicasAt(hashKey, raw, ttl, time.Now())
}

func (s *RedisSyncer) observeReplicasAt(hashKey string, raw map[string]string, ttl time.Duration, now time.Time) {
	observed := replicaObservation{count: int64(s.liveReplicas(raw)), at: now, extended: ttl > s.stateTTL}

	s.replicas.mu.Lock()
	defer s.replicas.mu.Unlock()
	if s.replicas.seen == nil {
		s.replicas.seen = map[string]replicaObservation{}
	}
	previous, seen := s.replicas.seen[hashKey]
	s.replicas.seen[hashKey] = observed
	if seen && previous.count == observed.count && now.Sub(s.replicas.live.at) <= s.stateTTL {
		// live already ranks at least as high, so this only refreshes its time.
		if observed.supersedes(s.replicas.live) {
			s.replicas.live = observed
		}
		// Rescanning every hash on each publication is quadratic in the number of
		// hashes, so an unchanged count reuses a derivation while an observation
		// supporting the cached maximum is still within stateTTL.
		return
	}
	var live replicaObservation
	for key, observation := range s.replicas.seen {
		if now.Sub(observation.at) > s.stateTTL {
			delete(s.replicas.seen, key)
			continue
		}
		if observation.supersedes(live) {
			live = observation
		}
	}
	s.replicas.live = live
	s.replicas.active.Store(live.count)
}

// supersedes reports whether the live count comes from o rather than from
// current, which is zero before the first observation.
func (o replicaObservation) supersedes(current replicaObservation) bool {
	switch {
	case current.count == 0:
		return true
	case o.extended != current.extended:
		return current.extended
	case o.count != current.count:
		return o.count > current.count
	default:
		return o.at.After(current.at)
	}
}

// liveReplicas counts this replica plus each peer that published a value field
// and has not published a draining marker. This replica counts itself
// unconditionally: it is live by definition, and if its own field were missed
// the count would come up one short and the budget would divide by too few.
func (s *RedisSyncer) liveReplicas(raw map[string]string) int {
	hasDraining := false
	for field := range raw {
		if strings.HasPrefix(field, drainingPrefix) {
			hasDraining = true
			break
		}
	}
	if !hasDraining {
		count := len(raw)
		if _, ok := raw[s.replicaID]; !ok {
			count++
		}
		return count
	}
	count := 1
	for field := range raw {
		if field == s.replicaID || strings.HasPrefix(field, drainingPrefix) {
			continue
		}
		if _, draining := raw[drainingPrefix+field]; draining {
			continue
		}
		count++
	}
	return count
}

// ActiveReplicas implements fwkdl.ReplicaCounter.
func (s *RedisSyncer) ActiveReplicas() (int, bool) {
	live := s.replicas.active.Load()
	if live <= 0 {
		return 0, false
	}
	return int(live), true
}
