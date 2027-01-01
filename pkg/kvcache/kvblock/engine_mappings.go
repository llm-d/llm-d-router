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

// engineMapping ties the engine keys of some tokens to their request keys. It has
// several engine keys when the engine's blocks are smaller than a canonical block,
// and several request keys when they are larger.
type engineMapping struct {
	engineKeys  []BlockHash
	requestKeys []BlockHash
	// entries counts the pod entries stored under the mapping.
	entries int32
	// idle reports whether the mapping is on the idle list, which prev and next link.
	idle       bool
	prev, next *engineMapping
}

// engineKeyRef is the table entry of an engine key.
type engineKeyRef struct {
	mapping *engineMapping
	// own holds the request keys of an engine key whose history differs from that of
	// the mapping it shares. It is nil otherwise.
	own *[]BlockHash
	// interior is set when the engine block ends inside a canonical block, so that no
	// child can be chained on it.
	interior bool
}

// requestKeys returns the request keys of the engine key. The mapping is not nil.
func (r engineKeyRef) requestKeys() []BlockHash {
	if r.own != nil {
		return *r.own
	}
	return r.mapping.requestKeys
}

// engineMappings resolves the engine keys that KV events name.
//
// A mapping stays while a pod entry is stored under it, because the engine names the
// block by one of its engine keys when it removes it. A mapping without entries is
// idle. An event can still name it, for example when an offload tier reports a block
// after the pod's other entries are gone. Idle mappings stay while the table holds at
// most size engine keys, and the one that has been idle longest goes first.
//
// The caller holds InMemoryIndex.mu for every method but resolve and len.
type engineMappings struct {
	size int
	// mu guards byEngineKey for resolve and len. A writer holds it together with
	// InMemoryIndex.mu.
	mu          sync.RWMutex
	byEngineKey map[BlockHash]engineKeyRef
	// oldest and newest are the ends of the idle list.
	oldest, newest *engineMapping
	// unsettled collects the mappings that may have no entries, for settle.
	unsettled []*engineMapping
}

func newEngineMappings(size int) *engineMappings {
	return &engineMappings{
		size:        size,
		byEngineKey: make(map[BlockHash]engineKeyRef),
	}
}

// len returns the number of engine keys.
func (t *engineMappings) len() int {
	t.mu.RLock()
	defer t.mu.RUnlock()
	return len(t.byEngineKey)
}

// resolve returns the table entry of an engine key. Its mapping is nil when the key
// is unknown.
func (t *engineMappings) resolve(engineKey BlockHash) engineKeyRef {
	t.mu.RLock()
	defer t.mu.RUnlock()
	return t.byEngineKey[engineKey]
}

// storeLocked maps engineKey, a slice of one key, to request keys. The table keeps
// both slices. shared is the mapping that another engine key of the same canonical
// block got in this write, or nil. The engine key joins it even when their histories
// differ, so that the pod entries holding it keep every engine key of the block. The
// caller also holds mu, and calls settle after it has stored the pod entries.
func (t *engineMappings) storeLocked(engineKey, requestKeys []BlockHash, interior bool, shared *engineMapping) *engineMapping {
	old, m := t.byEngineKey[engineKey[0]].mapping, shared
	if m == nil && old != nil && slices.Equal(old.requestKeys, requestKeys) {
		m = old
	}
	if old != nil && old != m {
		t.deleteLocked(engineKey[0])
	}
	if m == nil {
		m = &engineMapping{engineKeys: engineKey, requestKeys: requestKeys}
		t.unsettled = append(t.unsettled, m)
	} else if m != old {
		m.engineKeys = append(m.engineKeys, engineKey[0])
	}
	ref := engineKeyRef{mapping: m, interior: interior}
	if !slices.Equal(m.requestKeys, requestKeys) {
		own := requestKeys
		ref.own = &own
	}
	t.byEngineKey[engineKey[0]] = ref
	return m
}

// hold counts a pod entry that is stored under m, which can be nil.
func (t *engineMappings) hold(m *engineMapping) {
	if m == nil {
		return
	}
	if m.idle {
		t.unlink(m)
	}
	m.entries++
}

// release takes back the hold of a pod entry that is gone. The caller calls settle
// when it has released all of them.
func (t *engineMappings) release(m *engineMapping) {
	if m == nil {
		return
	}
	if m.entries--; m.entries == 0 {
		t.unsettled = append(t.unsettled, m)
	}
}

// settle makes the unsettled mappings idle that have no entries, and deletes idle
// ones until the table is down to size.
func (t *engineMappings) settle() {
	t.mu.Lock()
	defer t.mu.Unlock()
	for _, m := range t.unsettled {
		if m.entries == 0 && !m.idle && len(m.engineKeys) > 0 {
			t.link(m)
		}
	}
	clear(t.unsettled)
	t.unsettled = t.unsettled[:0]
	for len(t.byEngineKey) > t.size && t.oldest != nil {
		t.deleteLocked(t.oldest.engineKeys[0])
	}
}

// delete removes an engine key from the table and from its mapping.
func (t *engineMappings) delete(engineKey BlockHash) {
	t.mu.Lock()
	defer t.mu.Unlock()
	t.deleteLocked(engineKey)
}

func (t *engineMappings) deleteLocked(engineKey BlockHash) {
	m := t.byEngineKey[engineKey].mapping
	if m == nil {
		return
	}
	delete(t.byEngineKey, engineKey)
	m.engineKeys = slices.DeleteFunc(m.engineKeys, func(k BlockHash) bool { return k == engineKey })
	if m.idle && len(m.engineKeys) == 0 {
		t.unlink(m)
	}
}

// link appends m to the idle list.
func (t *engineMappings) link(m *engineMapping) {
	m.idle, m.prev = true, t.newest
	if m.prev != nil {
		m.prev.next = m
	} else {
		t.oldest = m
	}
	t.newest = m
}

// unlink removes m from the idle list.
func (t *engineMappings) unlink(m *engineMapping) {
	if m.prev != nil {
		m.prev.next = m.next
	} else {
		t.oldest = m.next
	}
	if m.next != nil {
		m.next.prev = m.prev
	} else {
		t.newest = m.prev
	}
	m.idle, m.prev, m.next = false, nil, nil
}
