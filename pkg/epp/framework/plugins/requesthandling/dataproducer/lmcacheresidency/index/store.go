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

package index

import "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/lmcacheresidency/coord"

// placementStore holds the placements of the chunk keys. The Index keeps the
// state of the feed (servers, sequences, snapshots) and calls the store for
// each change of a placement.
type placementStore interface {
	// store adds or replaces a placement. It returns the size of the
	// placement that it replaced, or 0.
	store(k Key, p Placement) int64
	// remove deletes the placement of one server on one tier and backend.
	remove(k Key, server string, tier coord.Tier, backend string) (int64, bool)
	// dropTier removes every placement of one tier on one server.
	dropTier(server string, tier coord.Tier)
	// replaceAll makes the store equal to a directory snapshot.
	replaceAll(fresh map[Key][]Placement)
	// getMany returns the placements of each key, in the order of keys.
	getMany(keys []Key) [][]Placement
	// len is the number of keys.
	len() int
	// concurrent is true when the store has its own lock, so replaceAll can
	// run outside the lock of the Index.
	concurrent() bool
}

// mapStore keeps the placements in a map that the Index owns. The lock of the
// Index guards it.
type mapStore struct {
	keys map[Key][]Placement
}

func newMapStore() *mapStore { return &mapStore{keys: map[Key][]Placement{}} }

func (m *mapStore) concurrent() bool { return false }

func (m *mapStore) len() int { return len(m.keys) }

func (m *mapStore) store(k Key, p Placement) int64 {
	ps := m.keys[k]
	for i := range ps {
		if ps[i].Server == p.Server && ps[i].Tier == p.Tier && ps[i].Backend == p.Backend {
			old := ps[i].Size
			ps[i] = p
			return old
		}
	}
	m.keys[k] = append(ps, p)
	return 0
}

func (m *mapStore) remove(k Key, server string, tier coord.Tier, backend string) (int64, bool) {
	ps := m.keys[k]
	for i := range ps {
		if ps[i].Server == server && ps[i].Tier == tier && ps[i].Backend == backend {
			size := ps[i].Size
			ps = append(ps[:i], ps[i+1:]...)
			if len(ps) == 0 {
				delete(m.keys, k)
			} else {
				m.keys[k] = ps
			}
			return size, true
		}
	}
	return 0, false
}

func (m *mapStore) dropTier(server string, tier coord.Tier) {
	for k, ps := range m.keys {
		kept := ps[:0]
		for _, p := range ps {
			if p.Server != server || p.Tier != tier {
				kept = append(kept, p)
			}
		}
		if len(kept) == 0 {
			delete(m.keys, k)
		} else {
			m.keys[k] = kept
		}
	}
}

func (m *mapStore) replaceAll(fresh map[Key][]Placement) { m.keys = fresh }

func (m *mapStore) getMany(keys []Key) [][]Placement {
	out := make([][]Placement, len(keys))
	for i, k := range keys {
		out[i] = m.keys[k]
	}
	return out
}
