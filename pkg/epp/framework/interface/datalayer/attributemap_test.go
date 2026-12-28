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
	"testing"

	"github.com/google/go-cmp/cmp"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
)

var (
	keyA = fwkplugin.NewDataKey("a", "test-producer")
	keyB = fwkplugin.NewDataKey("b", "test-producer")
)

type dummy struct {
	Text string
}

func (d *dummy) Clone() Cloneable {
	return &dummy{Text: d.Text}
}

type anotherDummy struct {
	Number int
}

func (d *anotherDummy) Clone() Cloneable {
	return &anotherDummy{Number: d.Number}
}

func TestExpectPutThenGetToMatch(t *testing.T) {
	attrs := NewAttributes()
	original := &dummy{"foo"}
	attrs.Put(keyA, original)

	got, ok := attrs.Get(keyA)
	assert.True(t, ok, "expected key to exist")
	assert.NotSame(t, original, got, "expected Get to return a clone, not original")

	dv, ok := got.(*dummy)
	assert.True(t, ok, "expected value to be of type *dummy")
	assert.Equal(t, "foo", dv.Text)

	_, ok = attrs.Get(keyB)
	assert.False(t, ok, "expected key not to exist")
}

func TestExpectKeysToMatchAdded(t *testing.T) {
	attrs := NewAttributes()
	keyX := fwkplugin.NewDataKey("x", "test-producer")
	keyY := fwkplugin.NewDataKey("y", "test-producer")
	attrs.Put(keyX, &dummy{"1"})
	attrs.Put(keyY, &dummy{"2"})

	keys := attrs.Keys()
	assert.Len(t, keys, 2)
	assert.ElementsMatch(t, keys, []fwkplugin.DataKey{keyX, keyY})
}

func TestCloneReturnsCopy(t *testing.T) {
	original := NewAttributes()
	keyK := fwkplugin.NewDataKey("k", "test-producer")
	original.Put(keyK, &dummy{"value"})

	cloned := original.Clone()

	kOrig, _ := original.Get(keyK)
	kClone, _ := cloned.Get(keyK)

	assert.NotSame(t, kOrig, kClone, "expected cloned value to be a different instance")
	if diff := cmp.Diff(kOrig, kClone); diff != "" {
		t.Errorf("Unexpected output (-want +got): %v", diff)
	}
}

func TestReadAttribute(t *testing.T) {
	// successful retrieval
	attrs := NewAttributes()
	original := &dummy{"foo"}
	attrs.Put(keyA, original)

	got, ok := ReadAttribute[*dummy](attrs, keyA)
	assert.True(t, ok, "expected key to exist and value to be of type *dummy")
	assert.NotSame(t, original, got, "expected Get to return a clone, not original")
	assert.Equal(t, "foo", got.Text)

	// missing key
	_, ok = ReadAttribute[*dummy](attrs, keyB)
	assert.False(t, ok, "expected key not to exist")

	// type mismatch
	other, ok := ReadAttribute[*anotherDummy](attrs, keyA)
	assert.False(t, ok, "expected type mismatch")
	assert.Nil(t, other) // zero value of pointer is nil

}

func TestKeysWithDifferentProducersAreDistinct(t *testing.T) {
	attrs := NewAttributes()
	attrs.Put(keyA, &dummy{"foo"})

	other := keyA.WithNonEmptyProducerName("other-producer")
	_, ok := attrs.Get(other)
	assert.False(t, ok, "expected key with a different producer name to be a distinct entry")

	attrs.Put(other, &dummy{"bar"})
	got, ok := attrs.Get(keyA)
	assert.True(t, ok)
	assert.Equal(t, "foo", got.(*dummy).Text, "expected the original entry to be untouched")
}

func TestPutIsolatesFromCallerMutation(t *testing.T) {
	attrs := NewAttributes()
	original := &dummy{"before"}
	attrs.Put(keyA, original)

	// Mutate the value the caller passed to Put after the call returns.
	original.Text = "after"

	got, ok := attrs.Get(keyA)
	assert.True(t, ok, "expected key to exist")
	assert.Equal(t, "before", got.(*dummy).Text, "expected stored value to be unaffected by caller mutation")
}

func TestDynamicAttribute(t *testing.T) {
	attrs := NewAttributes()

	val := &dummy{"live"}
	dynamic := &DynamicAttribute{
		Get: func() Cloneable {
			return val
		},
	}

	dynamicKey := fwkplugin.NewDataKey("dynamic", "test-producer")
	attrs.Put(dynamicKey, dynamic)

	// First read
	got, ok := attrs.Get(dynamicKey)
	assert.True(t, ok)
	assert.Equal(t, "live", got.(*dummy).Text)

	// Mutate the source value
	val.Text = "changed"

	// Second read should reflect change
	got2, ok := attrs.Get(dynamicKey)
	assert.True(t, ok)
	assert.Equal(t, "changed", got2.(*dummy).Text)
}

func TestOverlayAttributes_ReadThroughAndWriteIsolation(t *testing.T) {
	base := NewAttributes()
	base.Put(keyA, &dummy{"from-base"})

	overlay := NewOverlayAttributes(base)

	// Read-through returns a cloned copy so mutating it does not affect base.
	got, ok := overlay.Get(keyA)
	require.True(t, ok)
	got.(*dummy).Text = "mutated-by-caller"

	baseVal, ok := base.Get(keyA)
	require.True(t, ok)
	assert.Equal(t, "from-base", baseVal.(*dummy).Text)

	// Put writes only to the overlay and isolates from caller mutation.
	written := &dummy{"overlay-b"}
	overlay.Put(keyB, written)
	written.Text = "mutated-after-put"

	gotB, ok := overlay.Get(keyB)
	require.True(t, ok)
	assert.Equal(t, "overlay-b", gotB.(*dummy).Text)

	_, inBase := base.Get(keyB)
	assert.False(t, inBase, "overlay Put must not mutate base")

	// Put with nil value is a no-op and must not shadow base.
	overlay.Put(keyA, nil)
	gotA, ok := overlay.Get(keyA)
	require.True(t, ok)
	assert.Equal(t, "from-base", gotA.(*dummy).Text)
}

func TestOverlayAttributes_PutTypedNilClone(t *testing.T) {
	base := NewAttributes()
	base.Put(keyA, &dummy{"from-base"})

	overlay := NewOverlayAttributes(base)

	var typedNil *DynamicAttribute
	overlay.Put(keyA, typedNil)
	overlay.Put(keyB, typedNil)

	assert.Nil(t, overlay.(*overlayAttributes).state.Load(), "Put with nil Clone() must not allocate overlay state")

	gotA, ok := overlay.Get(keyA)
	require.True(t, ok)
	assert.Equal(t, "from-base", gotA.(*dummy).Text)

	_, ok = overlay.Get(keyB)
	assert.False(t, ok)

	assert.ElementsMatch(t, []fwkplugin.DataKey{keyA}, overlay.Keys())

	clonedA, ok := overlay.Clone().Get(keyA)
	require.True(t, ok)
	assert.Equal(t, "from-base", clonedA.(*dummy).Text)
}

func TestOverlayAttributes_ShadowingAndKeysDeduplication(t *testing.T) {
	keyC := fwkplugin.NewDataKey("c", "test-producer")
	base := NewAttributes()
	base.Put(keyA, &dummy{"base-a"})
	base.Put(keyB, &dummy{"base-b"})

	overlay := NewOverlayAttributes(base)
	assert.ElementsMatch(t, []fwkplugin.DataKey{keyA, keyB}, overlay.Keys())

	overlay.Put(keyB, &dummy{"overlay-b"})
	overlay.Put(keyC, &dummy{"overlay-c"})

	gotB, ok := overlay.Get(keyB)
	require.True(t, ok)
	assert.Equal(t, "overlay-b", gotB.(*dummy).Text)

	baseB, ok := base.Get(keyB)
	require.True(t, ok)
	assert.Equal(t, "base-b", baseB.(*dummy).Text)

	assert.ElementsMatch(t, []fwkplugin.DataKey{keyA, keyB, keyC}, overlay.Keys())
}

func TestOverlayAttributes_Peek(t *testing.T) {
	base := NewAttributes()
	base.Put(keyA, &dummy{"base-a"})

	overlay := NewOverlayAttributes(base)
	p := overlay.(peeker)

	// Before any Put, Peek delegates to base without cloning.
	basePeek, ok := base.(*Attributes).Peek(keyA)
	require.True(t, ok)
	overlayPeek, ok := p.Peek(keyA)
	require.True(t, ok)
	assert.Same(t, basePeek, overlayPeek, "Peek on untouched overlay should return base's stored instance")

	// After Put, Peek returns the overlay's stored instance without cloning.
	overlay.Put(keyA, &dummy{"overlay-a"})
	first, ok := p.Peek(keyA)
	require.True(t, ok)
	second, ok := p.Peek(keyA)
	require.True(t, ok)
	assert.Same(t, first, second)
	assert.Equal(t, "overlay-a", first.(*dummy).Text)

	// A DynamicAttribute in overlay that resolves to nil shadows base rather than falling through.
	overlay.Put(keyA, &DynamicAttribute{Get: func() Cloneable { return nil }})
	_, ok = overlay.Get(keyA)
	assert.False(t, ok)
	_, ok = p.Peek(keyA)
	assert.False(t, ok)
}

func TestOverlayAttributes_NilBase(t *testing.T) {
	overlay := NewOverlayAttributes(nil)

	_, ok := overlay.Get(keyA)
	assert.False(t, ok)
	_, ok = overlay.(peeker).Peek(keyA)
	assert.False(t, ok)
	assert.Empty(t, overlay.Keys())
	assert.Empty(t, overlay.Clone().Keys())

	overlay.Put(keyA, &dummy{"only-overlay"})
	got, ok := overlay.Get(keyA)
	require.True(t, ok)
	assert.Equal(t, "only-overlay", got.(*dummy).Text)
	assert.ElementsMatch(t, []fwkplugin.DataKey{keyA}, overlay.Keys())
}

func TestOverlayAttributes_CloneDecouplesFromBaseAndOverlay(t *testing.T) {
	base := NewAttributes()
	base.Put(keyA, &dummy{"base-a"})
	base.Put(keyB, &dummy{"base-b"})

	overlay := NewOverlayAttributes(base)
	overlay.Put(keyB, &dummy{"overlay-b"})

	cloned := overlay.Clone()

	// Mutating both base and overlay afterwards must not affect cloned.
	base.Put(keyA, &dummy{"base-a-updated"})
	overlay.Put(keyB, &dummy{"overlay-b-updated"})

	gotA, ok := cloned.Get(keyA)
	require.True(t, ok)
	assert.Equal(t, "base-a", gotA.(*dummy).Text)

	gotB, ok := cloned.Get(keyB)
	require.True(t, ok)
	assert.Equal(t, "overlay-b", gotB.(*dummy).Text)
}

func TestOverlayAttributes_ConcurrentAccess(t *testing.T) {
	base := NewAttributes()
	base.Put(keyA, &dummy{"base"})

	overlay := NewOverlayAttributes(base)
	p := overlay.(peeker)

	var wg sync.WaitGroup
	for range 8 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for range 200 {
				overlay.Put(keyB, &dummy{"overlay"})
				base.Put(keyA, &dummy{"base-updated"})
				_, _ = overlay.Get(keyA)
				_, _ = overlay.Get(keyB)
				_, _ = p.Peek(keyA)
				_, _ = p.Peek(keyB)
				_ = overlay.Keys()
				_ = overlay.Clone()
			}
		}()
	}
	wg.Wait()
}

type scopedPeekMap struct {
	AttributeMap
	denied fwkplugin.DataKey
	peeks  int
}

func (m *scopedPeekMap) Get(fwkplugin.DataKey) (Cloneable, bool) { panic("unexpected Get") }
func (m *scopedPeekMap) Peek(k fwkplugin.DataKey) (Cloneable, bool) {
	m.peeks++
	if k == m.denied {
		return nil, false
	}
	return m.AttributeMap.(peeker).Peek(k)
}

func TestPeekAttribute(t *testing.T) {
	t.Parallel()
	base, dynCur := NewAttributes(), &dummy{"live"}
	base.Put(keyA, &dummy{"base"})
	base.Put(keyB, &DynamicAttribute{Get: func() Cloneable { return dynCur }})
	wrongKey := fwkplugin.NewDataKey("wrong", "test-producer")
	base.Put(wrongKey, &anotherDummy{})
	rawBase, ok := base.(*Attributes).Peek(keyA)
	require.True(t, ok)
	baseVal := rawBase.(*dummy)
	scoped := &scopedPeekMap{AttributeMap: base, denied: keyB}
	getOnly := struct{ AttributeMap }{base}
	check := func(name string, attrs AttributeMap, key fwkplugin.DataKey, want *dummy, wantScopedPeeks int) {
		t.Run(name, func(t *testing.T) {
			before := scoped.peeks
			got, ok := PeekAttribute[*dummy](attrs, key)
			require.Equal(t, want != nil, ok)
			assert.Same(t, want, got)
			assert.Equal(t, wantScopedPeeks, scoped.peeks-before)
		})
	}
	check("nil_map", nil, keyA, nil, 0)
	check("base_hit", base, keyA, baseVal, 0)
	check("base_missing", base, fwkplugin.NewDataKey("miss", "test-producer"), nil, 0)
	check("overlay_passthrough", NewOverlayAttributes(base), keyA, baseVal, 0)
	check("dynamic_live", base, keyB, dynCur, 0)
	check("scoped_allowed", scoped, keyA, baseVal, 1)
	check("scoped_denied", scoped, keyB, nil, 1)
	check("scoped_wrong_type", scoped, wrongKey, nil, 1)
	check("get_only_wrong_type", getOnly, wrongKey, nil, 0)
	gotClone, ok := PeekAttribute[*dummy](getOnly, keyA)
	require.True(t, ok)
	assert.NotSame(t, baseVal, gotClone)
	assert.Equal(t, &dummy{"base"}, gotClone)
	base.Put(keyB, &DynamicAttribute{Get: func() Cloneable { return (*PollStatus)(nil) }})
	for _, m := range []AttributeMap{base, NewOverlayAttributes(base)} {
		got, peekOK := PeekAttribute[*PollStatus](m, keyB)
		assert.True(t, peekOK)
		assert.Nil(t, got)
		_, readOK := ReadAttribute[*PollStatus](m, keyB)
		assert.False(t, readOK)
	}
}
