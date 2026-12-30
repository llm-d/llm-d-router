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

package prefix

import (
	"encoding/binary"
	"math"
	"sync"
	"testing"

	"github.com/stretchr/testify/require"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
)

func encodeAll(t *testing.T, s *PrefixHashSet) [][]byte {
	t.Helper()
	var out [][]byte
	for gen := s.SequenceBase(); gen < s.SequenceTip(); gen++ {
		elem := s.AppendElement(nil, gen)
		require.Len(t, elem, s.ElementSize(gen), "ElementSize disagrees with AppendElement at gen %d", gen)
		out = append(out, elem)
	}
	return out
}

func encodeRetract(gen uint64) []byte {
	buf := make([]byte, 1, 9)
	buf[0] = retractMarker
	return binary.LittleEndian.AppendUint64(buf, gen)
}

func TestPrefixHashSetSequenceRoundTrip(t *testing.T) {
	src := &PrefixHashSet{Base: 7, Prompts: [][]uint64{{1, 2}, {1 << 63}, {}}}
	require.Equal(t, uint64(7), src.SequenceBase())
	require.Equal(t, uint64(10), src.SequenceTip())

	got, err := (&PrefixHashSet{}).NewSequence(7, encodeAll(t, src))
	require.NoError(t, err)
	require.Equal(t, uint64(7), got.SequenceBase())
	require.Equal(t, [][]uint64{{1, 2}, {1 << 63}, {}}, got.(*PrefixHashSet).Prompts)
}

func TestPrefixHashSetSequenceTipLimit(t *testing.T) {
	src := &PrefixHashSet{}
	last, err := src.NewSequence(math.MaxUint64-1, [][]byte{nil})
	require.NoError(t, err)
	require.Equal(t, uint64(math.MaxUint64), last.SequenceTip())

	unchanged, err := last.Advance(last.SequenceBase(), nil)
	require.NoError(t, err)
	require.Equal(t, last.SequenceTip(), unchanged.SequenceTip())

	_, err = src.NewSequence(math.MaxUint64-1, [][]byte{nil, nil})
	require.Error(t, err)
	_, err = src.Advance(math.MaxUint64, [][]byte{nil})
	require.Error(t, err)
}

func TestPrefixHashSetDecodeErrors(t *testing.T) {
	badRetract := encodeRetract(1)
	badRetract[0] = 1
	oversized := make([]byte, fwkdl.MaxSequencedElementBytes+8)
	prev := &PrefixHashSet{Base: 10, Prompts: [][]uint64{{1}}}

	for _, tc := range []struct {
		name string
		elem []byte
	}{
		{name: "not_multiple_of_8", elem: make([]byte, 7)},
		{name: "bad_9_byte_marker", elem: badRetract},
		{name: "exceeds_max_element_bytes", elem: oversized},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, err := (&PrefixHashSet{}).NewSequence(0, [][]byte{tc.elem})
			require.Error(t, err)

			_, err = prev.Advance(10, [][]byte{tc.elem})
			require.Error(t, err)
		})
	}
}

func TestPrefixHashSetAdvance(t *testing.T) {
	prev := &PrefixHashSet{Base: 10, Prompts: [][]uint64{{1}, {2}, {3}}}
	elem := (&PrefixHashSet{Prompts: [][]uint64{{4, 5}}}).AppendElement(nil, 0)

	for _, tc := range []struct {
		name     string
		base     uint64
		elems    [][]byte
		wantBase uint64
		want     [][]uint64
	}{
		{name: "append", base: 10, elems: [][]byte{elem}, wantBase: 10, want: [][]uint64{{1}, {2}, {3}, {4, 5}}},
		{name: "base_below_current", base: 5, elems: [][]byte{elem}, wantBase: 10, want: [][]uint64{{1}, {2}, {3}, {4, 5}}},
		{name: "evict_and_append", base: 12, elems: [][]byte{elem}, wantBase: 12, want: [][]uint64{{3}, {4, 5}}},
		{name: "evict_only", base: 11, wantBase: 11, want: [][]uint64{{2}, {3}}},
		{name: "base_past_tip", base: 20, elems: [][]byte{elem}, wantBase: 20, want: [][]uint64{{4, 5}}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, err := prev.Advance(tc.base, tc.elems)
			require.NoError(t, err)
			require.Equal(t, tc.wantBase, got.SequenceBase())
			require.Equal(t, tc.want, got.(*PrefixHashSet).Prompts)
		})
	}
	require.Equal(t, [][]uint64{{1}, {2}, {3}}, prev.Prompts, "Advance does not modify the receiver")
}

func TestPrefixHashSetAdvanceWithExistingDrops(t *testing.T) {
	prev := &PrefixHashSet{Base: 10}
	prev.AppendContent([]uint64{1})
	prev.AppendRetract(10)
	prev.AppendContent([]uint64{2})
	elem := (&PrefixHashSet{Prompts: [][]uint64{{3}}}).AppendElement(nil, 0)

	retained, err := prev.Advance(11, [][]byte{elem})
	require.NoError(t, err)
	retainedSet := retained.(*PrefixHashSet)
	require.Equal(t, uint64(11), retainedSet.SequenceBase())
	require.Equal(t, [][]uint64{nil, {2}, {3}}, retainedSet.Prompts)
	require.Equal(t, 9, retainedSet.ElementSize(11))
	require.Equal(t, encodeRetract(10), retainedSet.AppendElement(nil, 11))

	agedOut, err := prev.Advance(12, [][]byte{elem})
	require.NoError(t, err)
	agedOutSet := agedOut.(*PrefixHashSet)
	require.Equal(t, uint64(12), agedOutSet.SequenceBase())
	require.Equal(t, [][]uint64{{2}, {3}}, agedOutSet.Prompts)
	require.Nil(t, agedOutSet.drops, "drops becomes nil once all retractions age out")
}

func TestPrefixHashSetRetractionRoundTrip(t *testing.T) {
	src := &PrefixHashSet{Base: 4, Prompts: [][]uint64{{1}, {}, {3}}}
	src.AppendRetract(5)
	require.Equal(t, uint64(8), src.SequenceTip())
	got, err := (&PrefixHashSet{}).NewSequence(4, encodeAll(t, src))
	require.NoError(t, err)
	require.Equal(t, [][]uint64{{1}, {}, {3}, nil}, got.(*PrefixHashSet).Prompts)
	require.Equal(t, 9, got.(*PrefixHashSet).ElementSize(7))

	prev := &PrefixHashSet{Base: 4, Prompts: [][]uint64{{1}, {2}, {3}}}
	advanced, err := prev.Advance(4, [][]byte{src.AppendElement(nil, 7)})
	require.NoError(t, err)
	require.Equal(t, [][]uint64{{1}, {}, {3}, nil}, advanced.(*PrefixHashSet).Prompts)
	require.Equal(t, [][]uint64{{1}, {2}, {3}}, prev.Prompts)
}

func TestPrefixHashSetRetractEvictedAndDropSlots(t *testing.T) {
	prev := &PrefixHashSet{Base: 10}
	prev.AppendContent([]uint64{1})
	prev.AppendRetract(10)

	// Retract an already-evicted generation (below Base) and a drop slot itself (gen 11).
	got, err := prev.Advance(10, [][]byte{encodeRetract(5), encodeRetract(11)})
	require.NoError(t, err)
	gotSet := got.(*PrefixHashSet)
	require.Equal(t, [][]uint64{{1}, nil, nil, nil}, gotSet.Prompts)
	require.Equal(t, encodeRetract(10), gotSet.AppendElement(nil, 11), "retracting a drop slot preserves it")
	require.Equal(t, encodeRetract(5), gotSet.AppendElement(nil, 12))
	require.Equal(t, encodeRetract(11), gotSet.AppendElement(nil, 13))

	// The retraction consumes the last available generation.
	nearMax := &PrefixHashSet{Base: math.MaxUint64 - 3, Prompts: [][]uint64{{1}, {2}}}
	cleared, err := nearMax.Advance(nearMax.Base, [][]byte{encodeRetract(math.MaxUint64 - 2)})
	require.NoError(t, err)
	require.Equal(t, [][]uint64{{1}, {}, nil}, cleared.(*PrefixHashSet).Prompts)
	require.Equal(t, uint64(math.MaxUint64), cleared.SequenceTip())

	_, err = cleared.Advance(nearMax.Base, [][]byte{encodeRetract(nearMax.Base)})
	require.Error(t, err)
}

func TestPrefixHashSetAppendElementPreservesPrefix(t *testing.T) {
	src := &PrefixHashSet{Base: 2}
	src.AppendContent([]uint64{10, 20})
	src.AppendRetract(2)

	prefix := []byte{0xaa, 0xbb}
	promptOut := src.AppendElement(append([]byte(nil), prefix...), 2)
	require.Equal(t, prefix, promptOut[:2])
	require.Len(t, promptOut, 2+src.ElementSize(2))
	require.Equal(t, uint64(10), binary.LittleEndian.Uint64(promptOut[2:10]))
	require.Equal(t, uint64(20), binary.LittleEndian.Uint64(promptOut[10:18]))

	retractOut := src.AppendElement(append([]byte(nil), prefix...), 3)
	require.Equal(t, prefix, retractOut[:2])
	require.Len(t, retractOut, 2+src.ElementSize(3))
	require.Equal(t, encodeRetract(2), retractOut[2:])
}

func TestPrefixHashSetExactMaxElementBytes(t *testing.T) {
	exact := make([]uint64, fwkdl.MaxSequencedElementBytes/8)
	exact[0] = 42
	exact[len(exact)-1] = 99
	src := &PrefixHashSet{Prompts: [][]uint64{exact}}
	require.Equal(t, fwkdl.MaxSequencedElementBytes, src.ElementSize(0))

	got, err := (&PrefixHashSet{}).NewSequence(0, encodeAll(t, src))
	require.NoError(t, err)
	require.Equal(t, [][]uint64{exact}, got.(*PrefixHashSet).Prompts)
}

func TestPrefixHashSetOversizedPromptEncodesAsRetract(t *testing.T) {
	huge := make([]uint64, fwkdl.MaxSequencedElementBytes/8+1)
	src := &PrefixHashSet{Prompts: [][]uint64{{1}, huge, {2}}}
	require.Equal(t, 9, src.ElementSize(1))
	require.Equal(t, huge, src.Prompts[1], "the local prompt is kept")
	got, err := (&PrefixHashSet{}).NewSequence(0, encodeAll(t, src))
	require.NoError(t, err)
	require.Equal(t, [][]uint64{{1}, nil, {2}}, got.(*PrefixHashSet).Prompts)
}

func TestPrefixHashSetCloneKeepsBase(t *testing.T) {
	src := &PrefixHashSet{Base: 3}
	src.AppendContent([]uint64{1})
	src.AppendRetract(3)

	cloned := src.Clone().(*PrefixHashSet)
	require.Equal(t, uint64(3), cloned.Base)
	require.Equal(t, 9, cloned.ElementSize(4))
	require.Equal(t, encodeRetract(3), cloned.AppendElement(nil, 4))

	// Mutating the clone's drops must not affect src.
	cloned.drops[1].gen = 99
	cloned.AppendRetract(4)
	require.Equal(t, encodeRetract(3), src.AppendElement(nil, 4))
	require.Equal(t, uint64(5), src.SequenceTip())
}

func TestPrefixHashSetContentDigestInvalidatedOnAppend(t *testing.T) {
	set := &PrefixHashSet{Base: 1}
	set.AppendContent([]uint64{1, 2})
	d1 := set.ContentDigest()
	require.Equal(t, (&PrefixHashSet{Prompts: [][]uint64{{1, 2}}}).ContentDigest(), d1)

	set.AppendContent([]uint64{3})
	d2 := set.ContentDigest()
	require.NotEqual(t, d1, d2)
	require.Equal(t, (&PrefixHashSet{Prompts: [][]uint64{{1, 2}, {3}}}).ContentDigest(), d2)

	set.AppendRetract(1)
	d3 := set.ContentDigest()
	require.NotEqual(t, d2, d3)
	require.Equal(t, (&PrefixHashSet{Prompts: [][]uint64{{1, 2}, {3}, nil}}).ContentDigest(), d3)
}

func TestPrefixHashSetContentDigestConcurrentWithClone(t *testing.T) {
	set := &PrefixHashSet{Prompts: [][]uint64{{1, 2}, {3}}}
	want := hashPromptsRef(set.Prompts)
	var wg sync.WaitGroup
	for range 16 {
		wg.Go(func() {
			clone := set.Clone().(*PrefixHashSet)
			if set.ContentDigest() != want || clone.ContentDigest() != want {
				t.Error("inconsistent digest")
			}
			clone.Prompts[0][0] = 42
		})
	}
	wg.Wait()
	require.Equal(t, uint64(1), set.Prompts[0][0])
	require.True(t, set.digestCached.Load())
	require.Equal(t, want, set.digest.Load())
}

func TestPrefixHashSetEmptyContentDigestDoesNotMutate(t *testing.T) {
	set := &PrefixHashSet{}
	require.Equal(t, hashPromptsRef(nil), set.ContentDigest())
	require.False(t, set.digestCached.Load())
	require.Zero(t, set.digest.Load())
}

func TestPrefixHashSetAppendRetractPresizesDrops(t *testing.T) {
	const slots = 64
	set := &PrefixHashSet{Base: 1, Prompts: make([][]uint64, 0, slots)}
	set.AppendContent([]uint64{1})
	wantCap := max(cap(set.Prompts), len(set.Prompts)+1)
	set.AppendRetract(1)

	initialCap := cap(set.drops)
	require.Len(t, set.drops, 2)
	require.GreaterOrEqual(t, initialCap, wantCap)
	for i := uint64(2); i < slots; i++ {
		set.AppendContent([]uint64{i})
	}
	require.Len(t, set.drops, slots)
	require.Equal(t, initialCap, cap(set.drops), "filling pre-sized Prompts must not reallocate drops")

	tight := &PrefixHashSet{Prompts: [][]uint64{{1}}}
	tight.AppendRetract(0)
	require.Len(t, tight.drops, 2)
	require.GreaterOrEqual(t, cap(tight.drops), 2)
}
