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

// Package index keeps a local copy of the LMCache residency data: which
// server holds which chunk on which tier. It is fed by coordinator cache
// event batches and by directory snapshots, and it answers prefix lookups
// in the read order of LMCache.
package index

import (
	"encoding/hex"
	"sort"
	"strings"
	"sync"
	"time"

	attrlmcache "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/lmcache"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/lmcacheresidency/coord"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/lmcacheresidency/hash"
)

// Key identifies one chunk object: (model, cache salt, kv_rank, object
// group, chunk hash). LMCache keeps one key for each chunk, rank and group.
type Key struct {
	ModelName   string
	CacheSalt   string
	KVRank      int
	ObjectGroup int
	Hash        hash.Digest
}

// KeyFromWire converts a coordinator key. ok is false when the hex is not a
// 32-byte hash.
func KeyFromWire(k coord.ObjectKey) (Key, bool) {
	b, err := hex.DecodeString(k.ChunkHashHex)
	if err != nil || len(b) != hash.Size {
		return Key{}, false
	}
	var d hash.Digest
	copy(d[:], b)
	return Key{ModelName: k.ModelName, CacheSalt: k.CacheSalt, KVRank: k.KVRank, ObjectGroup: k.ObjectGroupID, Hash: d}, true
}

// Placement is one copy of a key.
type Placement struct {
	Server      string
	Incarnation int64
	Tier        coord.Tier
	Backend     string
	Shared      bool
	Size        int64
}

// Compartment is one (tier, backend) store of a server.
type Compartment struct {
	Tier    coord.Tier
	Backend string
}

// ServerState is what the index knows about one LMCache server.
type ServerState struct {
	ID          string
	Node        string
	IP          string
	P2P         bool
	Incarnation int64
	LastSeq     int64
	Incomplete  bool
	// IncompleteAt is the time of the last sequence gap. A snapshot whose read
	// started at or after that time holds what the gap lost.
	IncompleteAt time.Time
	LastSeen     time.Time
	Capacity     map[Compartment]int64
	Used         map[Compartment]int64
}

// ApplyResult says what ApplyBatch did with a batch.
type ApplyResult int

const (
	Applied ApplyResult = iota
	AppliedWithGap
	Duplicate
	StaleIncarnation
	Rejected
)

func (r ApplyResult) String() string {
	return [...]string{"applied", "applied_with_gap", "duplicate", "stale_incarnation", "rejected"}[r]
}

// Query is one prefix lookup: the keys of each chunk (one per rank and
// object group), the candidate servers, the L2 adapters in the server's
// --l2-adapter order, and the age after which a server counts as unknown.
type Query struct {
	Keys       [][]Key
	Servers    []string
	L2Order    []string
	StaleAfter time.Duration
}

// Match is the cached prefix one server can read: the tier of each chunk
// in order, stopping at the first chunk the server cannot read.
type Match struct {
	Tiers      []string
	Backends   []string // the L2 adapter for attrlmcache.TierL2 entries, "" otherwise
	Unknown    bool     // no event within StaleAfter: placements not trusted
	Incomplete bool     // events were lost: L1 placements may be missing
}

// Index is safe for concurrent use.
type Index struct {
	mu      sync.RWMutex
	keys    map[Key][]Placement
	servers map[string]*ServerState
	now     func() time.Time
	// models and l2Backends are the model names and L2 adapter names seen in
	// the last snapshot, for checking the configuration against the data.
	models     map[string]struct{}
	l2Backends map[string]struct{}
	// recording is true while a directory snapshot is read. pending holds
	// the batches that were applied in that time: the snapshot can be older
	// than they are, so ApplySnapshotAt applies them again after the swap.
	recording       bool
	pending         []coord.EventBatch
	pendingOverflow bool
}

// maxPendingBatches bounds the batches kept during one snapshot read.
const maxPendingBatches = 65536

// New returns an empty index.
func New() *Index {
	return &Index{keys: map[Key][]Placement{}, servers: map[string]*ServerState{}, now: time.Now}
}

func (ix *Index) server(id string) *ServerState {
	s, ok := ix.servers[id]
	if !ok {
		s = &ServerState{ID: id, Node: nodeFromInstanceID(id), Capacity: map[Compartment]int64{}, Used: map[Compartment]int64{}}
		ix.servers[id] = s
	}
	return s
}

// nodeFromInstanceID reads the node name the operator puts last in
// "<namespace>:<engine>:<node>". Empty when the id has no colon.
func nodeFromInstanceID(id string) string {
	if i := strings.LastIndexByte(id, ':'); i >= 0 {
		return id[i+1:]
	}
	return ""
}

// Server returns a copy of the server's state, or nil.
func (ix *Index) Server(id string) *ServerState {
	ix.mu.RLock()
	defer ix.mu.RUnlock()
	s, ok := ix.servers[id]
	if !ok {
		return nil
	}
	c := *s
	c.Capacity = cloneMap(s.Capacity)
	c.Used = cloneMap(s.Used)
	return &c
}

// Servers returns the ids of all known servers.
func (ix *Index) Servers() []string {
	ix.mu.RLock()
	defer ix.mu.RUnlock()
	out := make([]string, 0, len(ix.servers))
	for id := range ix.servers {
		out = append(out, id)
	}
	return out
}

func cloneMap(m map[Compartment]int64) map[Compartment]int64 {
	c := make(map[Compartment]int64, len(m))
	for k, v := range m {
		c[k] = v
	}
	return c
}

// SetInstances records the registry (node, IP, P2P status) and marks the
// registered servers as seen. Node comes from metadata["node"] when the
// server sent it, else from the instance_id suffix.
func (ix *Index) SetInstances(in []coord.Instance) {
	ix.mu.Lock()
	defer ix.mu.Unlock()
	now := ix.now()
	for _, i := range in {
		s := ix.server(i.InstanceID)
		if n, ok := i.Metadata["node"].(string); ok && n != "" {
			s.Node = n
		}
		s.IP = i.IP
		s.P2P = i.P2PAdvertisedURL != ""
		s.LastSeen = now
	}
}

// ServerForNode returns the id of the server on the node, or "".
func (ix *Index) ServerForNode(node string) string {
	ix.mu.RLock()
	defer ix.mu.RUnlock()
	for id, s := range ix.servers {
		if s.Node == node && node != "" {
			return id
		}
	}
	return ""
}

// ServerForIP returns the id of the server with the IP, or "".
func (ix *Index) ServerForIP(ip string) string {
	ix.mu.RLock()
	defer ix.mu.RUnlock()
	for id, s := range ix.servers {
		if s.IP == ip && ip != "" {
			return id
		}
	}
	return ""
}

// ApplyBatch applies one cache-event batch with the coordinator's gate
// rules: discard an older incarnation; on a newer one drop the server's L1
// placements, keep its L2 ones and clear the incomplete mark; discard a
// duplicate seq; mark a skipped seq as incomplete but apply the batch. The
// first batch seen from a server never counts as a gap, because the
// snapshot covers what came before.
func (ix *Index) ApplyBatch(b coord.EventBatch) ApplyResult {
	ix.mu.Lock()
	defer ix.mu.Unlock()
	s := ix.server(b.InstanceID)
	res := Applied
	switch {
	case b.Incarnation < s.Incarnation:
		return StaleIncarnation
	case b.Incarnation > s.Incarnation:
		if s.Incarnation != 0 {
			ix.dropTier(b.InstanceID, coord.TierL1)
		}
		s.Incarnation = b.Incarnation
		s.LastSeq = 0
		s.Incomplete = false
		s.Used = map[Compartment]int64{}
	}
	if s.LastSeq > 0 {
		if b.Seq <= s.LastSeq {
			return Duplicate
		}
		if b.Seq > s.LastSeq+1 {
			s.Incomplete = true
			s.IncompleteAt = ix.now()
			res = AppliedWithGap
		}
	}
	s.LastSeq = b.Seq
	s.LastSeen = ix.now()
	if !ix.applyEffects(b, s) {
		return Rejected
	}
	if ix.recording && (b.EventType == coord.EventStore || b.EventType == coord.EventDelete) {
		if len(ix.pending) < maxPendingBatches {
			ix.pending = append(ix.pending, b)
		} else {
			ix.pendingOverflow = true
		}
	}
	return res
}

// applyEffects applies the placements and the byte counts of one batch. It
// has no gate rules, and a second call with the same batch changes nothing.
// It returns false for an event type that is not known.
func (ix *Index) applyEffects(b coord.EventBatch, s *ServerState) bool {
	comp := Compartment{Tier: b.Tier, Backend: b.Backend}
	switch b.EventType {
	case coord.EventStore:
		for _, e := range b.Entries {
			k, ok := KeyFromWire(e.Key)
			if !ok {
				continue
			}
			old := ix.store(k, Placement{Server: b.InstanceID, Incarnation: b.Incarnation, Tier: b.Tier, Backend: b.Backend, Shared: b.Shared, Size: e.SizeBytes})
			s.Used[comp] += e.SizeBytes - old
		}
	case coord.EventDelete:
		for _, e := range b.Entries {
			k, ok := KeyFromWire(e.Key)
			if !ok {
				continue
			}
			if size, removed := ix.remove(k, b.InstanceID, b.Tier, b.Backend); removed {
				s.Used[comp] -= size
			}
		}
	case coord.EventConfig:
		s.Capacity[comp] = b.CapacityBytes
	case coord.EventAccess:
		// recency only; placements do not change
	default:
		return false
	}
	return true
}

// store adds or replaces a placement and returns the size of the placement
// that it replaced (0 when there was none).
func (ix *Index) store(k Key, p Placement) int64 {
	ps := ix.keys[k]
	for i := range ps {
		if ps[i].Server == p.Server && ps[i].Tier == p.Tier && ps[i].Backend == p.Backend {
			old := ps[i].Size
			ps[i] = p
			return old
		}
	}
	ix.keys[k] = append(ps, p)
	return 0
}

func (ix *Index) remove(k Key, server string, tier coord.Tier, backend string) (int64, bool) {
	ps := ix.keys[k]
	for i := range ps {
		if ps[i].Server == server && ps[i].Tier == tier && ps[i].Backend == backend {
			size := ps[i].Size
			ps = append(ps[:i], ps[i+1:]...)
			if len(ps) == 0 {
				delete(ix.keys, k)
			} else {
				ix.keys[k] = ps
			}
			return size, true
		}
	}
	return 0, false
}

// dropTier removes every placement of one tier on one server.
func (ix *Index) dropTier(server string, tier coord.Tier) {
	for k, ps := range ix.keys {
		kept := ps[:0]
		for _, p := range ps {
			if p.Server != server || p.Tier != tier {
				kept = append(kept, p)
			}
		}
		if len(kept) == 0 {
			delete(ix.keys, k)
		} else {
			ix.keys[k] = kept
		}
	}
}

// BeginSnapshot marks the start of a directory read and returns its time
// (the readAt of ApplySnapshotAt). From this call the index keeps the store
// and delete batches that it applies, and ApplySnapshotAt applies them again
// on top of the snapshot. Without this, the snapshot puts back a chunk that
// was deleted during the read, and it loses a chunk that was stored during
// the read. Call AbortSnapshot if the read fails.
func (ix *Index) BeginSnapshot() time.Time {
	ix.mu.Lock()
	defer ix.mu.Unlock()
	ix.recording = true
	ix.pending = nil
	ix.pendingOverflow = false
	return ix.now()
}

// AbortSnapshot ends a read that BeginSnapshot started and that gave no
// snapshot. The index is not changed.
func (ix *Index) AbortSnapshot() {
	ix.mu.Lock()
	defer ix.mu.Unlock()
	ix.recording = false
	ix.pending = nil
	ix.pendingOverflow = false
}

// ApplySnapshot is ApplySnapshotAt for a snapshot that was read now.
func (ix *Index) ApplySnapshot(keys []coord.KeyPlacements) {
	ix.ApplySnapshotAt(keys, ix.now())
}

// ApplySnapshotAt replaces the key map with a directory snapshot whose read
// started at readAt, and recomputes used bytes. Servers with placements are
// marked as seen. A server whose placements carry a newer incarnation
// restarts its sequence (as a newer incarnation on the stream does), so the
// stream can continue after the snapshot. The snapshot holds every placement
// of the directory, so it clears the incomplete mark of a server whose last
// sequence gap is not later than readAt. A gap after readAt can be missing
// from this snapshot: its mark stays until the next one. After the swap, the
// batches that were applied since BeginSnapshot are applied again, in their
// order, and only then are the marks cleared. The map is built
// before the lock is taken: the swap under the lock is O(servers), not
// O(keys).
func (ix *Index) ApplySnapshotAt(keys []coord.KeyPlacements, readAt time.Time) {
	fresh := make(map[Key][]Placement, len(keys))
	used := map[string]map[Compartment]int64{}
	maxInc := map[string]int64{}
	models := map[string]struct{}{}
	l2Backends := map[string]struct{}{}
	for _, kp := range keys {
		k, ok := KeyFromWire(kp.Key)
		if !ok {
			continue
		}
		models[k.ModelName] = struct{}{}
		ps := make([]Placement, 0, len(kp.Placements))
		for _, p := range kp.Placements {
			if p.Tier == coord.TierL2 {
				l2Backends[p.Backend] = struct{}{}
			}
			ps = append(ps, Placement{Server: p.InstanceID, Incarnation: p.Incarnation, Tier: p.Tier, Backend: p.Backend, Shared: p.Shared, Size: p.SizeBytes})
			u, ok := used[p.InstanceID]
			if !ok {
				u = map[Compartment]int64{}
				used[p.InstanceID] = u
			}
			u[Compartment{Tier: p.Tier, Backend: p.Backend}] += p.SizeBytes
			if p.Incarnation > maxInc[p.InstanceID] {
				maxInc[p.InstanceID] = p.Incarnation
			}
		}
		fresh[k] = ps
	}

	ix.mu.Lock()
	defer ix.mu.Unlock()
	now := ix.now()
	ix.keys = fresh
	ix.models = models
	ix.l2Backends = l2Backends
	for id, u := range used {
		s := ix.server(id)
		s.Used = u
		s.LastSeen = now
		if inc := maxInc[id]; inc > s.Incarnation {
			s.Incarnation = inc
			s.LastSeq = 0
			s.Incomplete = false
		}
	}
	// The snapshot can be older than the batches that were applied during
	// its read: apply them again. A batch of an incarnation older than the
	// one in the snapshot is discarded, as ApplyBatch does.
	for _, b := range ix.pending {
		s := ix.server(b.InstanceID)
		if b.Incarnation < s.Incarnation {
			continue
		}
		ix.applyEffects(b, s)
	}
	overflow := ix.pendingOverflow
	ix.recording, ix.pending, ix.pendingOverflow = false, nil, false
	for _, s := range ix.servers {
		if overflow {
			// some batches of the read were not kept: no server is known
			// to be complete until the next snapshot
			s.Incomplete, s.IncompleteAt = true, now
			continue
		}
		if s.Incomplete && !s.IncompleteAt.After(readAt) {
			s.Incomplete = false
		}
	}
}

// Models returns the model names seen in the last snapshot, sorted.
func (ix *Index) Models() []string {
	ix.mu.RLock()
	defer ix.mu.RUnlock()
	return sortedKeys(ix.models)
}

// L2Backends returns the L2 adapter names seen in the last snapshot, sorted.
func (ix *Index) L2Backends() []string {
	ix.mu.RLock()
	defer ix.mu.RUnlock()
	return sortedKeys(ix.l2Backends)
}

func sortedKeys(m map[string]struct{}) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}

func (ix *Index) placements(k Key) ([]Placement, bool) {
	ix.mu.RLock()
	defer ix.mu.RUnlock()
	ps, ok := ix.keys[k]
	return ps, ok
}

// Lookup answers the query for every server in Query.Servers. For each
// server the chunks are read in LMCache's order: its own L1, the L2
// adapters in L2Order (a shared placement counts for every server), then
// the L1 of P2P peers when the server itself has P2P on. A chunk counts
// only when every key of the chunk (all ranks and object groups) is at the
// same location. The prefix stops at the first chunk with no location.
func (ix *Index) Lookup(q Query) map[string]Match {
	ix.mu.RLock()
	defer ix.mu.RUnlock()
	now := ix.now()
	out := make(map[string]Match, len(q.Servers))
	for _, sid := range q.Servers {
		m := Match{}
		s, known := ix.servers[sid]
		if !known || (q.StaleAfter > 0 && now.Sub(s.LastSeen) > q.StaleAfter) {
			m.Unknown = true
			out[sid] = m
			continue
		}
		m.Incomplete = s.Incomplete
		for _, chunkKeys := range q.Keys {
			tier, backend := ix.firstLocation(chunkKeys, s, q.L2Order)
			if tier == "" {
				break
			}
			m.Tiers = append(m.Tiers, tier)
			m.Backends = append(m.Backends, backend)
		}
		out[sid] = m
	}
	return out
}

// firstLocation returns the first location in read order where server s
// has every key of the chunk, or "".
func (ix *Index) firstLocation(chunkKeys []Key, s *ServerState, l2Order []string) (string, string) {
	if len(chunkKeys) == 0 {
		return "", ""
	}
	if ix.all(chunkKeys, func(p Placement) bool { return p.Server == s.ID && p.Tier == coord.TierL1 }) {
		return attrlmcache.TierL1, ""
	}
	for _, adapter := range l2Order {
		if ix.all(chunkKeys, func(p Placement) bool {
			return p.Tier == coord.TierL2 && p.Backend == adapter && (p.Shared || p.Server == s.ID)
		}) {
			return attrlmcache.TierL2, adapter
		}
	}
	if len(l2Order) == 0 { // no adapter order configured: any L2 placement the server can read
		if ix.all(chunkKeys, func(p Placement) bool { return p.Tier == coord.TierL2 && (p.Shared || p.Server == s.ID) }) {
			return attrlmcache.TierL2, ""
		}
	}
	if s.P2P {
		if ix.all(chunkKeys, func(p Placement) bool {
			peer, ok := ix.servers[p.Server]
			return ok && peer.P2P && p.Server != s.ID && p.Tier == coord.TierL1
		}) {
			return attrlmcache.TierP2P, ""
		}
	}
	return "", ""
}

func (ix *Index) all(keys []Key, pred func(Placement) bool) bool {
	for _, k := range keys {
		found := false
		for _, p := range ix.keys[k] {
			if pred(p) {
				found = true
				break
			}
		}
		if !found {
			return false
		}
	}
	return true
}

// Stats is a small summary for logs and metrics.
type Stats struct {
	Keys    int
	Servers int
}

// Stats returns the current sizes.
// AnyIncomplete is true when a server has the incomplete mark: its event
// stream had a sequence gap that no snapshot has repaired.
func (ix *Index) AnyIncomplete() bool {
	ix.mu.RLock()
	defer ix.mu.RUnlock()
	for _, s := range ix.servers {
		if s.Incomplete {
			return true
		}
	}
	return false
}

func (ix *Index) Stats() Stats {
	ix.mu.RLock()
	defer ix.mu.RUnlock()
	return Stats{Keys: len(ix.keys), Servers: len(ix.servers)}
}
