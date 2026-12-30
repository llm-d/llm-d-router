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
// a lookup with the chunks of the prompt that each location holds.
package index

import (
	"context"
	"encoding/hex"
	"slices"
	"sort"
	"strconv"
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
	// Incarnation is the incarnation of the server in the last snapshot that
	// had a placement of the server. 0 is unknown.
	Incarnation int64
}

// Query is one lookup: the keys of each chunk (one per rank and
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
	// sharedBackends has, for each server that the coordinator reports the
	// modules of, the shared L2 backends that the server has. A server that
	// is absent has no data.
	sharedBackends map[string]map[string]struct{}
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
	seen := map[string]int64{}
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
			seen[p.InstanceID] = max(seen[p.InstanceID], p.Incarnation)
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
	for id, incarnation := range seen {
		srv := ix.server(id)
		srv.LastSeen = now
		srv.Incarnation = incarnation
	}
}

// SetUsage records which shared L2 backends each server has, from GET
// /instances/usage. A server with no module in the answer keeps no data, and
// the index then takes it as a reader of every shared backend.
func (ix *Index) SetUsage(usage []coord.InstanceUsage) {
	shared := make(map[string]map[string]struct{}, len(usage))
	for _, u := range usage {
		if len(u.Modules) == 0 {
			continue
		}
		set := map[string]struct{}{}
		for _, m := range u.Modules {
			if m.Tier == coord.TierL2 && m.Shared {
				set[m.Backend] = struct{}{}
			}
		}
		shared[u.InstanceID] = set
	}
	ix.mu.Lock()
	defer ix.mu.Unlock()
	ix.sharedBackends = shared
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

// Location is one place that holds chunks: the memory of a server, an L2
// backend of one server, or an L2 backend that many servers read.
type Location struct {
	// ID is "lmcache/<server>/l1", "lmcache/<server>/l2/<backend>" or
	// "lmcache/shared/<backend>".
	ID string
	// Tier is the device tier name.
	Tier string
	// Generation is the incarnation of the server, for its memory and for
	// its own L2 backends. It is empty when the incarnation is unknown. It
	// is also empty for a shared backend: the contents of a shared backend
	// stay when a server starts again, and the directory has no signal for a
	// backend that was emptied or replaced.
	Generation string
}

// Run is a sequence of chunks of the query that one location holds: the
// chunks [Start, End), counted from the first chunk of the prompt.
type Run struct {
	Location string
	Start    int
	End      int
}

// ServerRead is what one server can read.
type ServerRead struct {
	// Order has the IDs of the locations that the server reads and that
	// hold a chunk of the query, in the read order of the server: its
	// memory, then the L2 backends.
	Order []string
	// Unknown is true for a server that no snapshot of the last StaleAfter
	// has: its placements are not trusted.
	Unknown bool
}

// Readable is the answer to a query.
type Readable struct {
	Locations map[string]Location
	// Runs are sparse: a location can hold the second chunk of the prompt
	// and not the first.
	Runs    []Run
	Servers map[string]ServerRead
}

func l1Location(server string) string          { return "lmcache/" + server + "/l1" }
func l2Location(server, backend string) string { return "lmcache/" + server + "/l2/" + backend }
func sharedLocation(backend string) string     { return "lmcache/shared/" + backend }

// samePlace tells if two placements are in the same location.
func samePlace(a, b Placement) bool {
	if a.Tier != b.Tier || a.Shared != b.Shared || a.Backend != b.Backend {
		return false
	}
	return a.Shared || a.Server == b.Server
}

// LookupPlacements answers the query for every server in Query.Servers. The
// result has the chunks that each location holds, as runs, and the locations
// that each server reads. The locations are the L1 of each server, its own
// L2 backends and the shared L2 backends (limited to L2Order when it is
// set). A chunk is in a location only when every key of the chunk (all ranks
// and object groups) is in that location. A chunk is in the result also when
// the chunk before it is in no location. The P2P tier is not included.
//
// A server reads a shared backend when the usage data of the coordinator
// lists the backend for the server, or when the coordinator gave no usage
// data for the server.
//
// It copies the state of the servers under the lock, and then reads the
// store with ctx and with no lock held. It returns the error of the store,
// which includes the end of ctx.
func (ix *Index) LookupPlacements(ctx context.Context, q Query) (*Readable, error) {
	type serverView struct {
		generation string
		// shared is nil when the coordinator gave no usage data.
		shared map[string]struct{}
	}
	ix.mu.RLock()
	now := ix.now()
	usable := make(map[string]serverView, len(q.Servers))
	for _, sid := range q.Servers {
		if s, ok := ix.servers[sid]; ok && (q.StaleAfter <= 0 || now.Sub(s.LastSeen) <= q.StaleAfter) {
			v := serverView{shared: ix.sharedBackends[sid]}
			if s.Incarnation != 0 {
				v.generation = strconv.FormatInt(s.Incarnation, 10)
			}
			usable[sid] = v
		}
	}
	ix.mu.RUnlock()

	out := &Readable{Locations: map[string]Location{}, Servers: make(map[string]ServerRead, len(q.Servers))}
	var placements [][]Placement
	if len(usable) > 0 {
		flat := make([]Key, 0, len(q.Keys))
		for _, ks := range q.Keys {
			flat = append(flat, ks...)
		}
		var err error
		if placements, err = ix.st.getAll(ctx, flat); err != nil {
			return nil, err
		}
	}
	backendOK := func(b string) bool {
		return len(q.L2Order) == 0 || slices.Contains(q.L2Order, b)
	}
	// locationOf gives the location of a placement. ok is false for a
	// placement that no server of the query reads.
	locationOf := func(p Placement) (Location, bool) {
		switch {
		case p.Tier == coord.TierL1:
			v, ok := usable[p.Server]
			return Location{ID: l1Location(p.Server), Tier: ix.names.L1, Generation: v.generation}, ok
		case p.Tier == coord.TierL2 && p.Shared:
			return Location{ID: sharedLocation(p.Backend), Tier: ix.names.SharedL2}, backendOK(p.Backend)
		case p.Tier == coord.TierL2:
			v, ok := usable[p.Server]
			return Location{ID: l2Location(p.Server, p.Backend), Tier: ix.names.L2, Generation: v.generation}, ok && backendOK(p.Backend)
		}
		return Location{}, false
	}
	// open has, for each location, the position in out.Runs of its last run.
	open := map[string]int{}
	l2Seen := map[string]struct{}{}
	pos := 0
	for i, chunkKeys := range q.Keys {
		if len(placements) == 0 {
			break
		}
		chunk := placements[pos : pos+len(chunkKeys)]
		pos += len(chunkKeys)
		if len(chunk) == 0 {
			continue
		}
		for n, p := range chunk[0] {
			if slices.ContainsFunc(chunk[0][:n], func(o Placement) bool { return samePlace(o, p) }) {
				continue
			}
			loc, ok := locationOf(p)
			if !ok {
				continue
			}
			inAll := true
			for _, ps := range chunk[1:] {
				if !slices.ContainsFunc(ps, func(o Placement) bool { return samePlace(o, p) }) {
					inAll = false
					break
				}
			}
			if !inAll {
				continue
			}
			out.Locations[loc.ID] = loc
			if p.Tier == coord.TierL2 {
				l2Seen[p.Backend] = struct{}{}
			}
			if r, ok := open[loc.ID]; ok && out.Runs[r].End == i {
				out.Runs[r].End = i + 1
				continue
			}
			open[loc.ID] = len(out.Runs)
			out.Runs = append(out.Runs, Run{Location: loc.ID, Start: i, End: i + 1})
		}
	}

	// The L2 backends in the read order. Without L2Order the order of the
	// server is not known, and the backends are in the order of their names.
	backends := q.L2Order
	if len(backends) == 0 {
		backends = sortedKeys(l2Seen)
	}
	for _, sid := range q.Servers {
		v, ok := usable[sid]
		if !ok {
			out.Servers[sid] = ServerRead{Unknown: true}
			continue
		}
		var order []string
		add := func(id string) {
			if _, ok := out.Locations[id]; ok {
				order = append(order, id)
			}
		}
		add(l1Location(sid))
		for _, b := range backends {
			add(l2Location(sid, b))
			if _, reads := v.shared[b]; reads || v.shared == nil {
				add(sharedLocation(b))
			}
		}
		out.Servers[sid] = ServerRead{Order: order}
	}
	return out, nil
}
