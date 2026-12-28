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
	"fmt"
	"math"
	"slices"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
)

var _ fwkdl.SequencedValue = (*PrefixHashSet)(nil)

// A retraction element is 0x00 followed by the generation it withdraws.
// Prompt elements stay a multiple of 8, so the two encodings do not overlap.
const retractMarker byte = 0

type dropSlot struct {
	on  bool
	gen uint64
}

// SequenceBase is the generation of the oldest element.
func (s *PrefixHashSet) SequenceBase() uint64 { return s.Base }

// SequenceTip is one past the generation of the newest element.
func (s *PrefixHashSet) SequenceTip() uint64 { return s.Base + uint64(len(s.Prompts)) }

// ElementSize is the encoded size of the element at gen.
func (s *PrefixHashSet) ElementSize(gen uint64) int {
	if _, ok := s.wireRetract(gen); ok {
		return 9
	}
	return 8 * len(s.Prompts[gen-s.Base])
}

// AppendElement appends the encoding of the element at gen to dst.
func (s *PrefixHashSet) AppendElement(dst []byte, gen uint64) []byte {
	if target, ok := s.wireRetract(gen); ok {
		dst = slices.Grow(dst, 9)
		dst = append(dst, retractMarker)
		return binary.LittleEndian.AppendUint64(dst, target)
	}
	prompt := s.Prompts[gen-s.Base]
	dst = slices.Grow(dst, 8*len(prompt))
	for _, h := range prompt {
		dst = binary.LittleEndian.AppendUint64(dst, h)
	}
	return dst
}

// wireRetract reports the generation this element withdraws. A prompt larger
// than MaxSequencedElementBytes retracts its own generation.
func (s *PrefixHashSet) wireRetract(gen uint64) (uint64, bool) {
	if gen < s.Base {
		return 0, false
	}
	idx := gen - s.Base
	if target, ok := s.dropAt(idx); ok {
		return target, true
	}
	if idx < uint64(len(s.Prompts)) && 8*len(s.Prompts[idx]) > fwkdl.MaxSequencedElementBytes {
		return gen, true
	}
	return 0, false
}

func (s *PrefixHashSet) dropAt(index uint64) (uint64, bool) {
	if index >= uint64(len(s.drops)) || !s.drops[index].on {
		return 0, false
	}
	return s.drops[index].gen, true
}

// AppendContent appends a prompt element. Mutates the receiver; call only while
// building a set before publication.
func (s *PrefixHashSet) AppendContent(prompt []uint64) {
	s.Prompts = append(s.Prompts, prompt)
	if s.drops != nil {
		s.drops = append(s.drops, dropSlot{})
	}
	s.invalidateDigest()
}

// AppendRetract appends a retraction of gen. Mutates the receiver; call only
// while building a set before publication.
func (s *PrefixHashSet) AppendRetract(gen uint64) {
	if s.drops == nil {
		s.drops = make([]dropSlot, len(s.Prompts), max(cap(s.Prompts), len(s.Prompts)+1))
	}
	s.Prompts = append(s.Prompts, nil)
	s.drops = append(s.drops, dropSlot{on: true, gen: gen})
	s.invalidateDigest()
}

// Advance shares the retained prompt slices with s; prompts are not modified
// after they are published.
func (s *PrefixHashSet) Advance(base uint64, elems [][]byte) (fwkdl.SequencedValue, error) {
	start := max(base, s.Base)
	var out *PrefixHashSet
	if start < s.SequenceTip() {
		out = s.cloneFrom(start, len(elems))
	} else {
		out = &PrefixHashSet{Base: start}
	}
	if err := out.appendEncoded(elems); err != nil {
		return nil, err
	}
	return out, nil
}

func (s *PrefixHashSet) NewSequence(base uint64, elems [][]byte) (fwkdl.SequencedValue, error) {
	out := &PrefixHashSet{Base: base}
	if err := out.appendEncoded(elems); err != nil {
		return nil, err
	}
	return out, nil
}

func (s *PrefixHashSet) cloneFrom(start uint64, extra int) *PrefixHashSet {
	i := int(start - s.Base) //#nosec G115 -- start is in [s.Base, SequenceTip), so i indexes Prompts
	keep := len(s.Prompts) - i
	out := &PrefixHashSet{Base: start, Prompts: make([][]uint64, keep, keep+extra)}
	copy(out.Prompts, s.Prompts[i:])
	if len(s.drops) > 0 && slices.ContainsFunc(s.drops[i:], func(d dropSlot) bool { return d.on }) {
		out.drops = make([]dropSlot, keep, keep+extra)
		copy(out.drops, s.drops[i:])
	}
	return out
}

func (s *PrefixHashSet) appendEncoded(elems [][]byte) error {
	if tip := s.SequenceTip(); uint64(len(elems)) > math.MaxUint64-tip {
		return fmt.Errorf("prefix: sequence tip overflows uint64: %d + %d", tip, len(elems))
	}
	s.Prompts = slices.Grow(s.Prompts, len(elems))
	for _, elem := range elems {
		if len(elem) == 9 && elem[0] == retractMarker {
			gen := binary.LittleEndian.Uint64(elem[1:])
			s.clear(gen)
			s.AppendRetract(gen)
			continue
		}
		if len(elem) > fwkdl.MaxSequencedElementBytes {
			return fmt.Errorf("prefix: encoded prompt length %d exceeds limit %d", len(elem), fwkdl.MaxSequencedElementBytes)
		}
		if len(elem)%8 != 0 {
			return fmt.Errorf("prefix: encoded prompt length %d is not a multiple of 8", len(elem))
		}
		prompt := make([]uint64, len(elem)/8)
		for i := range prompt {
			prompt[i] = binary.LittleEndian.Uint64(elem[8*i:])
		}
		s.AppendContent(prompt)
	}
	return nil
}

// clear withdraws the prompt at gen when it is still in this set.
func (s *PrefixHashSet) clear(gen uint64) {
	if gen < s.Base || gen-s.Base >= uint64(len(s.Prompts)) {
		return
	}
	i := gen - s.Base
	if _, drop := s.dropAt(i); drop {
		return
	}
	s.Prompts[i] = []uint64{}
	s.invalidateDigest()
}

func (s *PrefixHashSet) invalidateDigest() {
	if s.digestCached.Load() {
		s.digestCached.Store(false)
	}
}
