/*
Copyright 2025 The Kubernetes Authors.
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

package datalayer

import (
	"sync"
	"sync/atomic"

	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
)

// Cloneable types support cloning of the value.
type Cloneable interface {
	Clone() Cloneable
}

// DynamicAttribute wraps a getter function to allow on-demand resolution of attributes.
type DynamicAttribute struct {
	Get func() Cloneable
}

// Clone implements Cloneable. It copies the function pointer.
func (d *DynamicAttribute) Clone() Cloneable {
	if d == nil {
		return nil
	}
	return &DynamicAttribute{Get: d.Get}
}

// AttributeMap is used to store flexible metadata or traits
// across different aspects of an inference server.
// Stored values must be Cloneable.
//
// Keys are DataKey values rather than strings so that a plugin can only reach
// an attribute through a key it holds -- the same value it names in Produces()
// or Consumes(). This removes the raw-string escape hatch by which a plugin
// could read or write an attribute unrelated to its declaration. Put is the
// canonical write entry point and is what Slot[T].Put calls; the slot is the
// recommended path because it additionally pins the value type at compile
// time.
type AttributeMap interface {
	// Put stores a clone of value under key so subsequent caller mutations to
	// value do not affect the stored entry.
	Put(fwkplugin.DataKey, Cloneable)
	Get(fwkplugin.DataKey) (Cloneable, bool)
	Keys() []fwkplugin.DataKey
	Clone() AttributeMap
}

// Attributes provides a goroutine-safe implementation of AttributeMap.
// Put is the only writer, so every key in the map is a DataKey.
type Attributes struct {
	data sync.Map // key: DataKey, value: attribute value (opaque, Cloneable)
}

// NewAttributes returns a new instance of Attributes.
func NewAttributes() AttributeMap {
	return &Attributes{}
}

// Put adds or updates an attribute in the map. The value is cloned before
// storage so that a caller mutating what it passed in after Put returns
// cannot affect the stored copy.
func (a *Attributes) Put(key fwkplugin.DataKey, value Cloneable) {
	if value != nil {
		a.data.Store(key, value.Clone())
	}
}

// Get retrieves an attribute by key, returning a cloned copy (or resolving it dynamically).
func (a *Attributes) Get(key fwkplugin.DataKey) (Cloneable, bool) {
	val, ok := a.data.Load(key)
	if !ok {
		return nil, false
	}
	return resolveAttribute(val, true)
}

// Peek returns the stored attribute without cloning. Callers must not mutate
// the result. DynamicAttribute is resolved but not cloned again (Get() is
// expected to return a fresh value). Prefer Get when the caller may write.
func (a *Attributes) Peek(key fwkplugin.DataKey) (Cloneable, bool) {
	val, ok := a.data.Load(key)
	if !ok {
		return nil, false
	}
	return resolveAttribute(val, false)
}

func resolveAttribute(val any, clone bool) (Cloneable, bool) {
	if dynamic, ok := val.(*DynamicAttribute); ok {
		val = dynamic.Get()
		if val == nil {
			return nil, false
		}
	}

	cloneable, ok := val.(Cloneable)
	if !ok {
		return nil, false
	}
	if clone {
		return cloneable.Clone(), true
	}
	return cloneable, true
}

// Keys returns all keys in the attribute map.
func (a *Attributes) Keys() []fwkplugin.DataKey {
	var keys []fwkplugin.DataKey
	a.data.Range(func(key, _ any) bool {
		keys = append(keys, key.(fwkplugin.DataKey))
		return true
	})
	return keys
}

// Clone creates a deep copy of the entire attribute map.
func (a *Attributes) Clone() AttributeMap {
	clone := NewAttributes()
	a.data.Range(func(key, value any) bool {
		if v, ok := value.(Cloneable); ok {
			clone.Put(key.(fwkplugin.DataKey), v)
		}
		return true
	})
	return clone
}

type peeker interface {
	Peek(fwkplugin.DataKey) (Cloneable, bool)
}

var (
	_ AttributeMap = (*Attributes)(nil)
	_ peeker       = (*Attributes)(nil)
	_ AttributeMap = (*overlayAttributes)(nil)
	_ peeker       = (*overlayAttributes)(nil)
)

// initialOverlayCapacity pre-sizes the per-request overlay map for the small
// number of keys data producers write per endpoint.
const initialOverlayCapacity = 4

type overlayState struct {
	mu      sync.RWMutex
	overlay map[fwkplugin.DataKey]Cloneable
}

// overlayAttributes is a goroutine-safe, copy-on-write AttributeMap backed by
// a read-only base map. Reads check the local overlay first and fall through
// to base without cloning the map. The overlay state is allocated lazily on
// the first Put, so untouched endpoints pay no map or lock allocation.
type overlayAttributes struct {
	base  AttributeMap
	state atomic.Pointer[overlayState]
}

// NewOverlayAttributes returns a goroutine-safe, copy-on-write AttributeMap
// that reads through to base without cloning it and stores Put writes in a
// lazily allocated local overlay. base may be nil; when shared with concurrent
// writers (such as datalayer extractors), base must itself be goroutine-safe.
func NewOverlayAttributes(base AttributeMap) AttributeMap {
	return &overlayAttributes{base: base}
}

func (a *overlayAttributes) ensureState() *overlayState {
	if st := a.state.Load(); st != nil {
		return st
	}
	fresh := &overlayState{}
	if a.state.CompareAndSwap(nil, fresh) {
		return fresh
	}
	return a.state.Load()
}

func (a *overlayAttributes) loadOverlay(key fwkplugin.DataKey) (Cloneable, bool) {
	st := a.state.Load()
	if st == nil {
		return nil, false
	}
	st.mu.RLock()
	val, ok := st.overlay[key]
	st.mu.RUnlock()
	return val, ok
}

// Put stores a cloned copy of value in the local overlay without modifying base.
func (a *overlayAttributes) Put(key fwkplugin.DataKey, value Cloneable) {
	if value == nil {
		return
	}

	cloned := value.Clone()
	if cloned == nil {
		return
	}

	st := a.ensureState()
	st.mu.Lock()
	if st.overlay == nil {
		st.overlay = make(map[fwkplugin.DataKey]Cloneable, initialOverlayCapacity)
	}
	st.overlay[key] = cloned
	st.mu.Unlock()
}

// Get retrieves an attribute from the overlay if present, otherwise from base,
// returning a cloned copy (or resolving a DynamicAttribute).
func (a *overlayAttributes) Get(key fwkplugin.DataKey) (Cloneable, bool) {
	if val, ok := a.loadOverlay(key); ok {
		return resolveAttribute(val, true)
	}
	if a.base == nil {
		return nil, false
	}
	return a.base.Get(key)
}

// Peek returns the stored attribute from the overlay or base without cloning.
// Callers must not mutate the result.
func (a *overlayAttributes) Peek(key fwkplugin.DataKey) (Cloneable, bool) {
	if val, ok := a.loadOverlay(key); ok {
		return resolveAttribute(val, false)
	}
	if a.base == nil {
		return nil, false
	}
	if p, ok := a.base.(peeker); ok {
		return p.Peek(key)
	}
	return a.base.Get(key)
}

// Keys returns the deduplicated union of keys in the overlay and base.
func (a *overlayAttributes) Keys() []fwkplugin.DataKey {
	st := a.state.Load()
	if st == nil {
		if a.base == nil {
			return nil
		}
		return a.base.Keys()
	}

	var baseKeys []fwkplugin.DataKey
	if a.base != nil {
		baseKeys = a.base.Keys()
	}

	st.mu.RLock()
	defer st.mu.RUnlock()

	keys := make([]fwkplugin.DataKey, 0, len(st.overlay)+len(baseKeys))
	for k := range st.overlay {
		keys = append(keys, k)
	}
	for _, k := range baseKeys {
		if _, shadowed := st.overlay[k]; !shadowed {
			keys = append(keys, k)
		}
	}
	return keys
}

// Clone returns an independent deep copy merging base and overlay entries,
// with overlay values taking precedence over base.
func (a *overlayAttributes) Clone() AttributeMap {
	var clone AttributeMap
	if a.base != nil {
		clone = a.base.Clone()
	} else {
		clone = NewAttributes()
	}

	st := a.state.Load()
	if st == nil {
		return clone
	}

	st.mu.RLock()
	defer st.mu.RUnlock()

	for k, v := range st.overlay {
		clone.Put(k, v)
	}
	return clone
}

// ReadAttribute retrieves attribute with the given key from AttributeMap and asserts it to type T.
// Second return value is 'false' if the key is not found or the type assertion fails.
func ReadAttribute[T Cloneable](attributeMap AttributeMap, key fwkplugin.DataKey) (T, bool) {
	var zero T

	raw, ok := attributeMap.Get(key)
	if !ok {
		return zero, false
	}

	val, ok := raw.(T)
	if !ok {
		return zero, false
	}

	return val, true
}

// PeekAttribute retrieves the attribute with the given key from attributeMap
// without cloning when attributeMap supports Peek, falling back to ReadAttribute
// when it does not. The returned value is a borrowed, read-only view and must
// not be mutated or retained. A DynamicAttribute getter may return a typed nil
// pointer with ok == true, so pointer callers must check for nil before
// dereferencing. The second return value is false if attributeMap is nil, the
// key is missing or denied, or the type assertion to T fails.
func PeekAttribute[T Cloneable](attributeMap AttributeMap, key fwkplugin.DataKey) (T, bool) {
	var zero T
	if attributeMap == nil {
		return zero, false
	}

	p, ok := attributeMap.(peeker)
	if !ok {
		return ReadAttribute[T](attributeMap, key)
	}

	raw, ok := p.Peek(key)
	if !ok {
		return zero, false
	}

	val, ok := raw.(T)
	if !ok {
		return zero, false
	}

	return val, true
}
