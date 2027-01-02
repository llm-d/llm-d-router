/*
Copyright 2027 The llm-d Authors.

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

package crossreplica

import (
	"cmp"
	"context"
	"crypto/rand"
	"encoding/binary"
	"maps"
	"math"
	"slices"
	"sync"
	"sync/atomic"
	"time"

	"k8s.io/utils/clock"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
)

const ReplicaFlowStateKeyPrefix = "flowcontrol-replica-state:"

// ReplicaFlowEntry holds one replica's flow control state. Only the receiver
// tracks time, so no timestamp crosses replicas. Fields are exported for gob.
type ReplicaFlowEntry struct {
	ReplicaID       uint64
	InFlight        uint64
	EvictableByBand map[int]int
	PendingReclaim  float64
	ReclaimEpoch    uint64
	Demand          float64
	EnforcedShare   float64
	HeldShare       float64
	LocalDrainRate  float64
}

// ReplicaFlowSnapshot holds one entry per replica in ascending ReplicaID order.
type ReplicaFlowSnapshot struct {
	Entries []ReplicaFlowEntry
}

func (s *ReplicaFlowSnapshot) Clone() fwkdl.Cloneable {
	entries := slices.Clone(s.Entries)
	for i := range entries {
		entries[i].EvictableByBand = maps.Clone(entries[i].EvictableByBand)
	}
	return &ReplicaFlowSnapshot{Entries: entries}
}

// aggregateReplicaFlowSnapshot takes the maximum per replica, so grouping,
// order and repeated inputs do not affect the union. Larger ReclaimEpoch wins,
// then InFlight, then the unsigned IEEE 754 bits of PendingReclaim, Demand,
// EnforcedShare, HeldShare and LocalDrainRate in order. The bits distinguish
// signed zeros and NaN payloads. Bands break remaining ties by count of keys,
// then lexicographically by sorted priorities, then by counts in that order.
// An empty map ranks above nil.
func aggregateReplicaFlowSnapshot(values []any) any {
	byID := make(map[uint64]ReplicaFlowEntry)
	for _, value := range values {
		s, ok := value.(*ReplicaFlowSnapshot)
		if !ok || s == nil {
			continue
		}
		for _, entry := range s.Entries {
			if prev, found := byID[entry.ReplicaID]; !found || compareFlowEntries(entry, prev) > 0 {
				byID[entry.ReplicaID] = entry
			}
		}
	}
	s := &ReplicaFlowSnapshot{}
	for _, id := range slices.Sorted(maps.Keys(byID)) {
		entry := byID[id]
		entry.EvictableByBand = maps.Clone(entry.EvictableByBand)
		s.Entries = append(s.Entries, entry)
	}
	return s
}

func compareFlowEntries(a, b ReplicaFlowEntry) int {
	bits := math.Float64bits
	if n := cmp.Or(
		cmp.Compare(a.ReclaimEpoch, b.ReclaimEpoch),
		cmp.Compare(a.InFlight, b.InFlight),
		cmp.Compare(bits(a.PendingReclaim), bits(b.PendingReclaim)),
		cmp.Compare(bits(a.Demand), bits(b.Demand)),
		cmp.Compare(bits(a.EnforcedShare), bits(b.EnforcedShare)),
		cmp.Compare(bits(a.HeldShare), bits(b.HeldShare)),
		cmp.Compare(bits(a.LocalDrainRate), bits(b.LocalDrainRate)),
		cmp.Compare(len(a.EvictableByBand), len(b.EvictableByBand)),
	); n != 0 {
		return n
	}
	x, y := a.EvictableByBand, b.EvictableByBand
	if x == nil && y != nil {
		return -1
	}
	if x != nil && y == nil {
		return 1
	}
	keys := slices.Sorted(maps.Keys(x))
	if n := slices.Compare(keys, slices.Sorted(maps.Keys(y))); n != 0 {
		return n
	}
	for _, key := range keys {
		if n := cmp.Compare(x[key], y[key]); n != 0 {
			return n
		}
	}
	return 0
}

// ReplicaFlowObservation records a peer's last observation and the start of
// its current reclaim epoch on the local monotonic clock.
type ReplicaFlowObservation struct {
	ReplicaFlowEntry
	ObservedAt     time.Time
	EpochChangedAt time.Time
}

// ReplicaFlowView has one writer, the publisher, and concurrent readers.
// Published maps and their entries are immutable.
type ReplicaFlowView struct {
	clock   clock.PassiveClock
	maxAge  time.Duration
	current atomic.Pointer[map[uint64]ReplicaFlowObservation]
}

// NewReplicaFlowView returns an empty view. Each successful refresh replaces
// the peer set. Only live peers with unchanged reclaim epochs keep their
// epoch times. Without a refresh, peers expire when their age exceeds maxAge.
// A nil clock uses the real clock. Negative maxAge values count as zero.
func NewReplicaFlowView(clk clock.PassiveClock, maxAge time.Duration) *ReplicaFlowView {
	if clk == nil {
		clk = clock.RealClock{}
	}
	return &ReplicaFlowView{clock: clk, maxAge: max(maxAge, 0)}
}

func (v *ReplicaFlowView) load() map[uint64]ReplicaFlowObservation {
	if current := v.current.Load(); current != nil {
		return *current
	}
	return nil
}

func (v *ReplicaFlowView) observe(snapshot *ReplicaFlowSnapshot) {
	now := v.clock.Now()
	prev := v.load()
	next := make(map[uint64]ReplicaFlowObservation, len(snapshot.Entries))
	for _, entry := range snapshot.Entries {
		peer, seen := prev[entry.ReplicaID]
		if !seen || now.Sub(peer.ObservedAt) > v.maxAge || peer.ReclaimEpoch != entry.ReclaimEpoch {
			peer.EpochChangedAt = now
		}
		peer.ObservedAt = now
		peer.ReplicaFlowEntry = entry
		peer.EvictableByBand = maps.Clone(entry.EvictableByBand)
		next[entry.ReplicaID] = peer
	}
	v.current.Store(&next)
}

// Snapshot returns a caller-owned copy of the live peers without taking a
// lock or reading the syncer.
func (v *ReplicaFlowView) Snapshot() map[uint64]ReplicaFlowObservation {
	current := v.load()
	now := v.clock.Now()
	live := make(map[uint64]ReplicaFlowObservation, len(current))
	for id, peer := range current {
		if now.Sub(peer.ObservedAt) > v.maxAge {
			continue
		}
		peer.EvictableByBand = maps.Clone(peer.EvictableByBand)
		live[id] = peer
	}
	return live
}

// Each process uses one nonzero ID across publish cycles and pool scopes.
var localReplicaID = sync.OnceValue(func() uint64 {
	var buf [8]byte
	for {
		_, _ = rand.Read(buf[:])
		if id := binary.LittleEndian.Uint64(buf[:]); id != 0 {
			return id
		}
	}
})

func newReplicaFlowSource(syncer fwkdl.CrossReplicaSyncer, scope string, view *ReplicaFlowView,
	read func() ReplicaFlowEntry) *crossReplicaSource {
	id := localReplicaID()
	spec := fwkdl.CrossReplicaSpec{
		StateKey: fwkdl.StateKey(ReplicaFlowStateKeyPrefix + scope),
		Read: func(string) fwkdl.Cloneable {
			entry := read()
			entry.ReplicaID = id
			entry.EvictableByBand = maps.Clone(entry.EvictableByBand)
			return &ReplicaFlowSnapshot{Entries: []ReplicaFlowEntry{entry}}
		},
		Aggregate: aggregateReplicaFlowSnapshot,
	}
	// Get combines the live local value with the peers. Supply the empty
	// snapshot so consumers can account for local requests separately.
	peers := spec
	peers.Read = func(string) fwkdl.Cloneable { return &ReplicaFlowSnapshot{} }
	return &crossReplicaSource{
		spec: spec,
		ids:  func() []string { return []string{snapshotID} },
		afterPublish: func(ctx context.Context) error {
			value, ok, err := syncer.Get(ctx, peers, snapshotID)
			if err != nil {
				return err
			}
			if snapshot, valid := value.(*ReplicaFlowSnapshot); ok && valid && snapshot != nil {
				view.observe(snapshot)
			}
			return nil
		},
	}
}
