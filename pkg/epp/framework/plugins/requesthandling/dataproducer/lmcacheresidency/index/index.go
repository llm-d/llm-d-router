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

// Package index keeps the LMCache residency data: which server holds which
// chunk on which tier. The placements are entries of a kvblock.Index that
// other producers also use. The package keeps the state of the feed (servers,
// sequences, snapshots). It is fed by coordinator cache event batches and by
// directory snapshots, and it answers prefix lookups with one prefix for each
// tier.
package index

import (
	"context"
	"encoding/hex"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/lmcacheresidency/coord"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/lmcacheresidency/hash"
	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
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

// Index is safe for concurrent use. It has two locks, so that a slow call of
// the store (a network call, for an index in Redis) does not stop the
// lookups of the requests.
type Index struct {
	// applyMu puts the writers in sequence: ApplyBatch and the snapshot
	// calls. A writer holds it during its calls of the store. A lookup does
	// not take it.
	applyMu sync.Mutex
	// mu guards the fields below st and names. No call of the store is made
	// with mu held.
	mu sync.RWMutex
	// st has its own lock.
	st      *sharedStore
	names   TierNames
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

// New returns an index that keeps its placements in kv, an index that other
// producers also use. The chunk keys have their own key namespace, and each
// entry has a node or pool scope. names gives the device tier names of the
// entries.
func New(kv kvblock.Index, names TierNames) *Index {
	names = names.WithDefaults()
	return &Index{st: newSharedStore(kv, names), names: names, servers: map[string]*ServerState{}, now: time.Now}
}

func (ix *Index) server(id string) *ServerState {
	s, ok := ix.servers[id]
	if !ok {
		s = &ServerState{ID: id, Node: nodeFromInstanceID(id)}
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
	ix.applyMu.Lock()
	defer ix.applyMu.Unlock()
	res, dropL1, apply := ix.gate(b)
	if dropL1 {
		ix.st.dropTier(b.InstanceID, coord.TierL1)
	}
	if apply {
		ix.applyEffects(b)
	}
	return res
}

// gate applies the gate rules of ApplyBatch to the state of the server. It
// makes no call of the store. dropL1 is true when the L1 placements of the
// server must go. apply is true when the placements of the batch must be
// applied.
func (ix *Index) gate(b coord.EventBatch) (res ApplyResult, dropL1, apply bool) {
	ix.mu.Lock()
	defer ix.mu.Unlock()
	s := ix.server(b.InstanceID)
	res = Applied
	switch {
	case b.Incarnation < s.Incarnation:
		return StaleIncarnation, false, false
	case b.Incarnation > s.Incarnation:
		dropL1 = s.Incarnation != 0
		s.Incarnation = b.Incarnation
		s.LastSeq = 0
		s.Incomplete = false
	}
	if s.LastSeq > 0 {
		if b.Seq <= s.LastSeq {
			return Duplicate, dropL1, false
		}
		if b.Seq > s.LastSeq+1 {
			s.Incomplete = true
			s.IncompleteAt = ix.now()
			res = AppliedWithGap
		}
	}
	s.LastSeq = b.Seq
	s.LastSeen = ix.now()
	switch b.EventType {
	case coord.EventStore, coord.EventDelete:
		if ix.recording {
			if len(ix.pending) < maxPendingBatches {
				ix.pending = append(ix.pending, b)
			} else {
				ix.pendingOverflow = true
			}
		}
	case coord.EventConfig, coord.EventAccess:
		// capacity and recency only; placements do not change
	default:
		return Rejected, dropL1, false
	}
	return res, dropL1, true
}

// applyEffects applies the placements of one batch to the store, with one
// call of the store for the batch. It has no gate rules, and a second call
// with the same batch changes nothing. The caller holds applyMu and does not
// hold mu.
func (ix *Index) applyEffects(b coord.EventBatch) {
	if b.EventType != coord.EventStore && b.EventType != coord.EventDelete {
		return
	}
	keys := make([]Key, 0, len(b.Entries))
	for _, e := range b.Entries {
		if k, ok := KeyFromWire(e.Key); ok {
			keys = append(keys, k)
		}
	}
	if len(keys) == 0 {
		return
	}
	if b.EventType == coord.EventStore {
		ix.st.storeMany(keys, Placement{Server: b.InstanceID, Incarnation: b.Incarnation, Tier: b.Tier, Backend: b.Backend, Shared: b.Shared})
		return
	}
	ix.st.removeMany(keys, b.InstanceID, b.Tier, b.Backend)
}

// BeginSnapshot marks the start of a directory read and returns its time
// (the readAt of ApplySnapshotAt). From this call the index keeps the store
// and delete batches that it applies, and ApplySnapshotAt applies them again
// on top of the snapshot. Without this, the snapshot puts back a chunk that
// was deleted during the read, and it loses a chunk that was stored during
// the read. Call AbortSnapshot if the read fails.
func (ix *Index) BeginSnapshot() time.Time {
	// applyMu: a batch that is in its calls of the store is complete before
	// the read starts.
	ix.applyMu.Lock()
	defer ix.applyMu.Unlock()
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
	ix.applyMu.Lock()
	defer ix.applyMu.Unlock()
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

// ApplySnapshotAt replaces the placements with a directory snapshot whose
// read started at readAt. Servers with placements are marked as seen. A server whose placements carry a newer incarnation
// restarts its sequence (as a newer incarnation on the stream does), so the
// stream can continue after the snapshot. The snapshot holds every placement
// of the directory, so it clears the incomplete mark of a server whose last
// sequence gap is not later than readAt. A gap after readAt can be missing
// from this snapshot: its mark stays until the next one. After the swap, the
// batches that were applied since BeginSnapshot are applied again, in their
// order, and only then are the marks cleared. The calls of the store are
// made with applyMu held and mu not held, so a long write stops the other
// writers and does not stop the lookups.
//
// A server can restart while the snapshot is read. The pages that were read
// before the restart hold its L1 placements of the old incarnation, and the
// new incarnation does not have them. After the swap, the L1 placements of
// an incarnation older than the current one of the server are removed, as
// ApplyBatch does on a newer incarnation. This step is O(keys), and it runs
// only when the snapshot holds such a placement.
func (ix *Index) ApplySnapshotAt(keys []coord.KeyPlacements, readAt time.Time) {
	fresh := make(map[Key][]Placement, len(keys))
	seen := map[string]struct{}{}
	maxInc := map[string]int64{}
	minL1Inc := map[string]int64{}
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
			ps = append(ps, Placement{Server: p.InstanceID, Incarnation: p.Incarnation, Tier: p.Tier, Backend: p.Backend, Shared: p.Shared})
			seen[p.InstanceID] = struct{}{}
			if p.Incarnation > maxInc[p.InstanceID] {
				maxInc[p.InstanceID] = p.Incarnation
			}
			if p.Tier == coord.TierL1 {
				if m, ok := minL1Inc[p.InstanceID]; !ok || p.Incarnation < m {
					minL1Inc[p.InstanceID] = p.Incarnation
				}
			}
		}
		fresh[k] = ps
	}

	ix.applyMu.Lock()
	defer ix.applyMu.Unlock()
	ix.st.replaceAll(fresh)

	ix.mu.Lock()
	now := ix.now()
	ix.models = models
	ix.l2Backends = l2Backends
	for id := range seen {
		s := ix.server(id)
		s.LastSeen = now
		if inc := maxInc[id]; inc > s.Incarnation {
			s.Incarnation = inc
			s.LastSeq = 0
			s.Incomplete = false
		}
	}
	// older: the servers whose L1 placements in the snapshot are of an
	// incarnation older than the current one.
	older := map[string]int64{}
	for id, inc := range minL1Inc {
		if s := ix.server(id); inc < s.Incarnation {
			older[id] = s.Incarnation
		}
	}
	// The snapshot can be older than the batches that were applied during
	// its read: they are applied again below. A batch of an incarnation
	// older than the one in the snapshot is discarded, as ApplyBatch does.
	pending := make([]coord.EventBatch, 0, len(ix.pending))
	for _, b := range ix.pending {
		if b.Incarnation >= ix.server(b.InstanceID).Incarnation {
			pending = append(pending, b)
		}
	}
	overflow := ix.pendingOverflow
	ix.recording, ix.pending, ix.pendingOverflow = false, nil, false
	ix.mu.Unlock()

	ix.dropOlderL1(fresh, older)
	for _, b := range pending {
		ix.applyEffects(b)
	}

	ix.mu.Lock()
	defer ix.mu.Unlock()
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

// dropOlderL1 removes the L1 placements of a snapshot whose incarnation is
// older than the current incarnation of their server. older gives that
// current incarnation for each such server. The caller holds applyMu and does
// not hold mu.
func (ix *Index) dropOlderL1(snapshot map[Key][]Placement, older map[string]int64) {
	if len(older) == 0 {
		return
	}
	drop := map[string][]Key{}
	for k, ps := range snapshot {
		for _, p := range ps {
			if inc, ok := older[p.Server]; ok && p.Tier == coord.TierL1 && p.Incarnation < inc {
				drop[p.Server] = append(drop[p.Server], k)
			}
		}
	}
	for server, keys := range drop {
		ix.st.removeMany(keys, server, coord.TierL1, "")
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

// Stats is a small summary for logs and metrics.
type Stats struct {
	Keys    int
	Servers int
}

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

// Stats returns the current sizes.
func (ix *Index) Stats() Stats {
	ix.mu.RLock()
	defer ix.mu.RUnlock()
	return Stats{Keys: ix.st.len(), Servers: len(ix.servers)}
}

// TierNames returns the device tier names of this index.
func (ix *Index) TierNames() TierNames { return ix.names }

// TierMatch is the cached prefix of one server, tier by tier.
type TierMatch struct {
	// Chunks is, for each tier name, the number of chunks from the first
	// chunk until the first chunk that the server cannot read from that tier.
	// A chunk that is in two tiers counts in both.
	Chunks map[string]int
	// ReadOrder is the number of chunks from the first chunk until the first
	// chunk that the server can read from no tier. It is the prefix that
	// LMCache loads. It is larger than each value of Chunks when the prefix
	// changes tier in the middle.
	ReadOrder  int
	Unknown    bool // no event within StaleAfter: placements not trusted
	Incomplete bool // events were lost: L1 placements may be missing
}

// LookupByTier answers the query for every server in Query.Servers, with one
// prefix for each tier. The tiers are the L1 of the server, its own L2
// backends and the shared L2 backends (limited to L2Order when it is set).
// A chunk counts for a tier only when every key of the chunk (all ranks and
// object groups) is in that tier. The P2P tier is not included.
//
// It copies the state of the servers under the lock, and then makes one call
// of the store with ctx and with no lock held. It returns the error of that
// call, which includes the end of ctx.
func (ix *Index) LookupByTier(ctx context.Context, q Query) (map[string]TierMatch, error) {
	type serverView struct{ incomplete bool }
	ix.mu.RLock()
	now := ix.now()
	usable := make(map[string]serverView, len(q.Servers))
	for _, sid := range q.Servers {
		if s, ok := ix.servers[sid]; ok && (q.StaleAfter <= 0 || now.Sub(s.LastSeen) <= q.StaleAfter) {
			usable[sid] = serverView{incomplete: s.Incomplete}
		}
	}
	ix.mu.RUnlock()

	out := make(map[string]TierMatch, len(q.Servers))
	var placements [][]Placement
	if len(usable) > 0 {
		flat := make([]Key, 0, len(q.Keys))
		for _, ks := range q.Keys {
			flat = append(flat, ks...)
		}
		var err error
		if placements, err = ix.st.getPrefix(ctx, flat); err != nil {
			return nil, err
		}
	}
	backendOK := func(b string) bool {
		if len(q.L2Order) == 0 {
			return true
		}
		for _, a := range q.L2Order {
			if a == b {
				return true
			}
		}
		return false
	}
	for _, sid := range q.Servers {
		s, ok := usable[sid]
		if !ok {
			out[sid] = TierMatch{Unknown: true}
			continue
		}
		preds := [3]func(Placement) bool{
			func(p Placement) bool { return p.Tier == coord.TierL1 && p.Server == sid },
			func(p Placement) bool {
				return p.Tier == coord.TierL2 && !p.Shared && p.Server == sid && backendOK(p.Backend)
			},
			func(p Placement) bool { return p.Tier == coord.TierL2 && p.Shared && backendOK(p.Backend) },
		}
		names := [3]string{ix.names.L1, ix.names.L2, ix.names.SharedL2}
		open := [3]bool{true, true, true}
		count := [3]int{}
		m := TierMatch{Chunks: map[string]int{}, Incomplete: s.incomplete}
		readOpen := true
		pos := 0
		for _, chunkKeys := range q.Keys {
			chunk := placements[pos : pos+len(chunkKeys)]
			pos += len(chunkKeys)
			any := false
			for t := range preds {
				in := len(chunk) > 0
				for _, ps := range chunk {
					found := false
					for _, p := range ps {
						if preds[t](p) {
							found = true
							break
						}
					}
					if !found {
						in = false
						break
					}
				}
				if in {
					any = true
					if open[t] {
						count[t]++
					}
				} else {
					open[t] = false
				}
			}
			if readOpen && any {
				m.ReadOrder++
			} else {
				readOpen = false
			}
			if !readOpen && !open[0] && !open[1] && !open[2] {
				break
			}
		}
		for t, n := range count {
			if n > m.Chunks[names[t]] {
				m.Chunks[names[t]] = n
			}
		}
		out[sid] = m
	}
	return out, nil
}
