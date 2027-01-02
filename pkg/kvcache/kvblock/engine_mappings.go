/*
Copyright 2025 The llm-d Authors.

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

package kvblock

import (
	"slices"
	"sync"
)

// engineMapping ties the engine keys of some tokens to their request keys. The holders
// of a mapping name it by its slot number in engineMappings, and zero stands for none.
type engineMapping struct {
	// engineKey and requestKey are the keys of a mapping that has one of each.
	engineKey  BlockHash
	requestKey [1]BlockHash
	// entries counts the pod entries stored under the mapping, or is one of the two
	// states of a mapping without entries.
	entries int32
	// prev and next link the idle list.
	prev, next uint32
	// keys is the slot of the mapping's keys in engineMappings.keys when it has or had
	// several of one kind, zero when engineKey and requestKey are its keys, or
	// engineKeyGone when only requestKey is.
	keys uint32
}

const (
	// mappingIdle marks a mapping on the idle list.
	mappingIdle = -1
	// mappingFree marks a slot without a mapping.
	mappingFree = -2

	engineKeyGone = ^uint32(0)
)

// mappingKeys holds the keys of a mapping with several engine keys, as when the
// engine's blocks are smaller than a canonical block, or several request keys, as when
// they are larger. The request keys never change, so readers keep them.
type mappingKeys struct {
	engine, request []BlockHash
}

// engineMappings resolves the engine keys that KV events name.
//
// A mapping stays while a pod entry is stored under it, because the engine names the
// block by one of its engine keys when it removes it. A mapping without entries is
// idle. An event can still name it, for example when an offload tier reports a block
// after the pod's other entries are gone. Idle mappings stay while the table holds at
// most size engine keys, and the one that has been idle longest goes first.
//
// The caller holds InMemoryIndex.mu for every method but len, requestKeys, and
// lastRequestKey.
type engineMappings struct {
	size int
	// mu guards byEngineKey and the keys of the mappings for readers. A writer holds
	// it together with InMemoryIndex.mu.
	mu sync.RWMutex
	// byEngineKey holds the slot of an engine key's mapping, shifted left by one bit.
	// Bit 0 is set when the engine block ends inside a canonical block, so that no
	// child can be chained on it.
	byEngineKey map[BlockHash]uint32
	mappings    slab[engineMapping]
	keys        slab[mappingKeys]
	// oldest and newest are the ends of the idle list.
	oldest, newest uint32
	// unsettled collects the mappings that may have no entries, for settle. A slot is
	// freed only by settle, so the slots a write has at hand stay its own until then.
	unsettled []uint32
}

const interiorBit = 1

func newEngineMappings(size int) *engineMappings {
	return &engineMappings{
		size:        size,
		byEngineKey: make(map[BlockHash]uint32),
	}
}

// len returns the number of engine keys.
func (t *engineMappings) len() int {
	t.mu.RLock()
	defer t.mu.RUnlock()
	return len(t.byEngineKey)
}

// lastRequestKey returns the last request key of an engine key's mapping. interior is
// set when the engine block ends inside a canonical block, and found is not when the
// engine key is unknown.
func (t *engineMappings) lastRequestKey(engineKey BlockHash) (key BlockHash, interior, found bool) {
	t.mu.RLock()
	defer t.mu.RUnlock()
	ref, found := t.byEngineKey[engineKey]
	if !found {
		return EmptyBlockHash, false, false
	}
	requestKeys := t.requestKeysLocked(ref >> 1)
	return requestKeys[len(requestKeys)-1], ref&interiorBit != 0, true
}

// requestKeys returns the request keys of each engine key's mapping, nil for an engine
// key that is unknown.
func (t *engineMappings) requestKeys(engineKeys []BlockHash) [][]BlockHash {
	groups := make([][]BlockHash, len(engineKeys))
	// A mapping's slot can go to other keys, so its request key is copied.
	single := make([]BlockHash, len(engineKeys))
	t.mu.RLock()
	defer t.mu.RUnlock()
	for i, engineKey := range engineKeys {
		slot := t.byEngineKey[engineKey] >> 1
		if slot == 0 {
			continue
		}
		if m := t.mappings.at(slot); m.hasKeys() {
			groups[i] = t.keys.at(m.keys).request
		} else {
			single[i] = m.requestKey[0]
			groups[i] = single[i : i+1 : i+1]
		}
	}
	return groups
}

// hasKeys reports whether the mapping's keys are in engineMappings.keys.
func (m *engineMapping) hasKeys() bool {
	return m.keys != 0 && m.keys != engineKeyGone
}

// resolveLocked returns the mapping of an engine key, or zero.
func (t *engineMappings) resolveLocked(engineKey BlockHash) uint32 {
	return t.byEngineKey[engineKey] >> 1
}

// requestKeysLocked returns the request keys of a mapping, which are valid until the
// caller settles.
func (t *engineMappings) requestKeysLocked(slot uint32) []BlockHash {
	m := t.mappings.at(slot)
	if m.hasKeys() {
		return t.keys.at(m.keys).request
	}
	return m.requestKey[:]
}

// storeLocked maps engineKey to request keys. The table keeps a slice of several
// request keys. shared is the mapping that another engine key of the same canonical
// block got in this write, or zero. The caller also holds mu, and calls settle after
// it has stored the pod entries.
func (t *engineMappings) storeLocked(engineKey BlockHash, requestKeys []BlockHash, interior bool, shared uint32) uint32 {
	old, slot := t.resolveLocked(engineKey), shared
	if slot == 0 && old != 0 && slices.Equal(t.requestKeysLocked(old), requestKeys) {
		slot = old
	}
	if old != 0 && old != slot {
		t.deleteLocked(engineKey)
	}
	if slot == 0 {
		slot = t.mappings.take()
		m := t.mappings.at(slot)
		*m = engineMapping{engineKey: engineKey}
		if len(requestKeys) == 1 {
			m.requestKey[0] = requestKeys[0]
		} else {
			m.keys = t.keys.take()
			*t.keys.at(m.keys) = mappingKeys{engine: []BlockHash{engineKey}, request: requestKeys}
		}
		t.unsettled = append(t.unsettled, slot)
	} else if slot != old {
		t.addEngineKey(slot, engineKey)
	}
	ref := slot << 1
	if interior {
		ref |= interiorBit
	}
	t.byEngineKey[engineKey] = ref
	return slot
}

// addEngineKey adds an engine key to a mapping.
func (t *engineMappings) addEngineKey(slot uint32, engineKey BlockHash) {
	m := t.mappings.at(slot)
	switch m.keys {
	case engineKeyGone:
		m.engineKey, m.keys = engineKey, 0
	case 0:
		m.keys = t.keys.take()
		*t.keys.at(m.keys) = mappingKeys{engine: []BlockHash{m.engineKey, engineKey}, request: []BlockHash{m.requestKey[0]}}
	default:
		keys := t.keys.at(m.keys)
		keys.engine = append(keys.engine, engineKey)
	}
}

// held reports whether a pod entry is stored under a mapping.
func (t *engineMappings) held(slot uint32) bool {
	return t.mappings.at(slot).entries > 0
}

// hold counts n pod entries that are stored under a mapping, which can be zero.
func (t *engineMappings) hold(slot uint32, n int) {
	if slot == 0 || n == 0 {
		return
	}
	m := t.mappings.at(slot)
	if m.entries == mappingIdle {
		t.unlink(m)
	}
	m.entries += int32(n) //#nosec G115 -- a request key has at most podCacheSize entries
}

// release takes back the hold of n pod entries that are gone. The caller calls settle
// when it has released all of them.
func (t *engineMappings) release(slot uint32, n int) {
	if slot == 0 || n == 0 {
		return
	}
	m := t.mappings.at(slot)
	if m.entries -= int32(n); m.entries == 0 { //#nosec G115 -- as in hold
		t.unsettled = append(t.unsettled, slot)
	}
}

// settle makes the unsettled mappings idle that have no entries, and deletes idle
// ones until the table is down to size.
func (t *engineMappings) settle() {
	if len(t.unsettled) == 0 && len(t.byEngineKey) <= t.size {
		return
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	t.sortOutUnsettled()
	for len(t.byEngineKey) > t.size && t.oldest != 0 {
		t.deleteLocked(t.firstEngineKey(t.oldest))
	}
	// The mappings that lost their last engine key above.
	t.sortOutUnsettled()
}

// sortOutUnsettled links the unsettled mappings without entries to the idle list, and
// frees those without engine keys. The caller holds mu.
func (t *engineMappings) sortOutUnsettled() {
	for _, slot := range t.unsettled {
		m := t.mappings.at(slot)
		switch {
		case m.entries != 0:
		case t.named(m):
			t.link(slot)
		default:
			if m.hasKeys() {
				*t.keys.at(m.keys) = mappingKeys{}
				t.keys.release(m.keys)
			}
			m.entries = mappingFree
			t.mappings.release(slot)
		}
	}
	t.unsettled = t.unsettled[:0]
}

// named reports whether the mapping has an engine key.
func (t *engineMappings) named(m *engineMapping) bool {
	if m.hasKeys() {
		return len(t.keys.at(m.keys).engine) > 0
	}
	return m.keys != engineKeyGone
}

// firstEngineKey returns the first engine key of a mapping that has one.
func (t *engineMappings) firstEngineKey(slot uint32) BlockHash {
	m := t.mappings.at(slot)
	if m.hasKeys() {
		return t.keys.at(m.keys).engine[0]
	}
	return m.engineKey
}

// delete removes an engine key from the table and from its mapping. The caller calls
// settle afterwards.
func (t *engineMappings) delete(engineKey BlockHash) {
	t.mu.Lock()
	defer t.mu.Unlock()
	t.deleteLocked(engineKey)
}

func (t *engineMappings) deleteLocked(engineKey BlockHash) {
	slot := t.resolveLocked(engineKey)
	if slot == 0 {
		return
	}
	delete(t.byEngineKey, engineKey)
	m := t.mappings.at(slot)
	if m.hasKeys() {
		keys := t.keys.at(m.keys)
		keys.engine = slices.DeleteFunc(keys.engine, func(k BlockHash) bool { return k == engineKey })
	} else {
		m.keys = engineKeyGone
	}
	if m.entries == mappingIdle && !t.named(m) {
		t.unlink(m)
		t.unsettled = append(t.unsettled, slot)
	}
}

// link appends a mapping without entries to the idle list.
func (t *engineMappings) link(slot uint32) {
	m := t.mappings.at(slot)
	m.entries, m.prev, m.next = mappingIdle, t.newest, 0
	if m.prev != 0 {
		t.mappings.at(m.prev).next = slot
	} else {
		t.oldest = slot
	}
	t.newest = slot
}

// unlink removes an idle mapping from the idle list.
func (t *engineMappings) unlink(m *engineMapping) {
	if m.prev != 0 {
		t.mappings.at(m.prev).next = m.next
	} else {
		t.oldest = m.next
	}
	if m.next != 0 {
		t.mappings.at(m.next).prev = m.prev
	} else {
		t.newest = m.prev
	}
	m.entries, m.prev, m.next = 0, 0, 0
}
