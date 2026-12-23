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
// other producers also use. The package keeps the state of the LMCache
// servers. It is fed by snapshots of the coordinator directory, and it answers
// prefix lookups with one prefix for each tier.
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
	Server  string
	Tier    coord.Tier
	Backend string
	Shared  bool
}

// ServerState is what the index knows about one LMCache server.
type ServerState struct {
	ID       string
	Node     string
	IP       string
	P2P      bool
	LastSeen time.Time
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
	// applyMu puts the snapshots in sequence. ApplySnapshot holds it during
	// its calls of the store. A lookup does not take it.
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
}

// New returns an index that keeps its placements in kv, an index that other
// producers also use. The chunk keys have their own key namespace, and each
// entry has a node or pool scope. names gives the device tier names of the
// entries.
func New(kv kvblock.Index, names TierNames) *Index {
	names = names.WithDefaults()
	return &Index{st: newSharedStore(kv, names), names: names, servers: map[string]*ServerState{}, now: time.Now}
}

// SetEntriesPerKey sets the maximum number of placements that the index
// puts into one key of the kvblock index. Call it before the first snapshot.
// n must not be more than the limit of entries for each key of that index.
func (ix *Index) SetEntriesPerKey(n int) {
	if n > 0 {
		ix.st.perKey = n
	}
}

// SetFullWriteInterval sets the time between two full writes of the
// placements. Between them, a snapshot writes only its changes. Call it
// before the first snapshot.
func (ix *Index) SetFullWriteInterval(d time.Duration) {
	if d > 0 {
		ix.st.fullEvery = d
	}
}

// serverRetention is the time that the index keeps a server that is not in
// the registry and has no placement.
const serverRetention = 10 * time.Minute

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
	// Remove the servers that left: not in the registry and with no
	// placement for serverRetention.
	for id, s := range ix.servers {
		if now.Sub(s.LastSeen) > serverRetention {
			delete(ix.servers, id)
		}
	}
}

// pick returns the id of the server that match accepts. When more than one
// server matches (a server that started again with a new id, before the old
// id is removed), it returns the server that was seen last, and for equal
// times the smallest id. The result does not depend on the map order.
func (ix *Index) pick(match func(*ServerState) bool) string {
	ix.mu.RLock()
	defer ix.mu.RUnlock()
	var best *ServerState
	for _, s := range ix.servers {
		if !match(s) {
			continue
		}
		if best == nil || s.LastSeen.After(best.LastSeen) || (s.LastSeen.Equal(best.LastSeen) && s.ID < best.ID) {
			best = s
		}
	}
	if best == nil {
		return ""
	}
	return best.ID
}

// ServerForNode returns the id of the server on the node, or "".
func (ix *Index) ServerForNode(node string) string {
	if node == "" {
		return ""
	}
	return ix.pick(func(s *ServerState) bool { return s.Node == node })
}

// ServerForIP returns the id of the server with the IP, or "".
func (ix *Index) ServerForIP(ip string) string {
	if ip == "" {
		return ""
	}
	return ix.pick(func(s *ServerState) bool { return s.IP == ip })
}

// ApplySnapshot replaces the placements with a snapshot of the directory.
// The servers that have a placement are marked as seen. The calls of the
// store are made with applyMu held and mu not held, so a long write stops
// the next snapshot and does not stop the lookups.
func (ix *Index) ApplySnapshot(keys []coord.KeyPlacements) {
	fresh := make(map[Key][]Placement, len(keys))
	seen := map[string]struct{}{}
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
			ps = append(ps, Placement{Server: p.InstanceID, Tier: p.Tier, Backend: p.Backend, Shared: p.Shared})
			seen[p.InstanceID] = struct{}{}
		}
		fresh[k] = ps
	}

	ix.applyMu.Lock()
	defer ix.applyMu.Unlock()
	ix.st.replaceAll(fresh)

	ix.mu.Lock()
	defer ix.mu.Unlock()
	now := ix.now()
	ix.models = models
	ix.l2Backends = l2Backends
	for id := range seen {
		ix.server(id).LastSeen = now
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
	ReadOrder int
	Unknown   bool // not seen within StaleAfter: placements not trusted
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
	ix.mu.RLock()
	now := ix.now()
	usable := make(map[string]struct{}, len(q.Servers))
	for _, sid := range q.Servers {
		if s, ok := ix.servers[sid]; ok && (q.StaleAfter <= 0 || now.Sub(s.LastSeen) <= q.StaleAfter) {
			usable[sid] = struct{}{}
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
		if _, ok := usable[sid]; !ok {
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
		m := TierMatch{Chunks: map[string]int{}}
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
