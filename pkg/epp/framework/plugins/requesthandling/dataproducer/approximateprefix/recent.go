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

package approximateprefix

import (
	"encoding/binary"
	"slices"
	"sync"

	"github.com/llm-d/llm-d-router/pkg/common/clamp"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
)

// windowSlot is one sequenced element. A drop slot retracts dropGen.
// Empty hashes are a withdrawn prompt.
type windowSlot struct {
	hashes  []uint64
	drop    bool
	dropGen uint64
}

// endpointWindow holds one endpoint's sequenced elements. slots[start:] are
// live. Trimmed elements stay in front of start until compaction moves the live
// tail to the front, so trimming is amortized constant per element.
type endpointWindow struct {
	mu    sync.Mutex // guards the fields below; held by the caller of each method
	slots []windowSlot
	start int
	// total is the hash count of live content slots.
	total int
	// base is the generation of slots[start]. It advances by one for each
	// element trimmed, so a generation always names the same element.
	base   uint64
	cached *attrprefix.PrefixHashSet
}

// recentWindow buffers recently recorded prompt hash sequences per endpoint.
// Each content slot is one prompt's hashes starting at block 0. max caps both
// total hashes across live prompts and total slots (including withdrawn and
// drop slots) so cross-replica publish payloads stay bounded.
//
// A stored prompt is never modified. record and replace store a fresh copy,
// and eviction, compaction, and removal change only the outer slice. keySet
// and sequenced rely on this to read prompts after releasing the window's lock.
type recentWindow struct {
	// mu guards pending and minBase, and is taken before endpointWindow.mu.
	// sequenced and keySet release it before they copy a window. The methods
	// that append hold it until they are done; see forget.
	mu      sync.RWMutex
	pending map[string]*endpointWindow
	minBase uint64
	max     int
}

func newRecentWindow(max int) *recentWindow {
	if max <= 0 {
		max = defaultLRUCapacityPerServer
	}
	return &recentWindow{
		pending: make(map[string]*endpointWindow),
		max:     max,
	}
}

// record appends one prompt's hashes for endpointID and trims oldest slots
// until both the total hash count and the total slot count are at most max. A
// single oversized prompt is head-capped to max so matching still anchors at
// block 0. It returns the stored entry, which replace identifies by its backing
// array.
func (w *recentWindow) record(endpointID string, hashes []blockHash) []uint64 {
	if len(hashes) == 0 {
		return nil
	}
	cp := w.headCopy(hashes)
	w.mu.RLock()
	if buf := w.pending[endpointID]; buf != nil {
		buf.mu.Lock()
		buf.push(cp, w.max)
		buf.mu.Unlock()
		w.mu.RUnlock()
		return cp
	}
	w.mu.RUnlock()

	w.mu.Lock()
	defer w.mu.Unlock()

	buf := w.pending[endpointID]
	if buf == nil {
		buf = &endpointWindow{base: w.minBase}
		w.pending[endpointID] = buf
	}
	buf.mu.Lock()
	defer buf.mu.Unlock()
	buf.push(cp, w.max)
	return cp
}

// replace swaps the entry that record returned as entry for hashes. A stream
// element is published once, so the old slot is withdrawn and the new hashes
// are appended as the newest slot. It does nothing when the entry has already
// been withdrawn or trimmed, or the endpoint forgotten, so entries recorded
// since, including an equal prompt of another request, are left as they are.
func (w *recentWindow) replace(endpointID string, entry []uint64, hashes []blockHash) {
	if len(entry) == 0 || len(hashes) == 0 {
		return
	}
	w.mu.RLock()
	defer w.mu.RUnlock()

	buf := w.pending[endpointID]
	if buf == nil {
		return
	}
	buf.mu.Lock()
	defer buf.mu.Unlock()
	for j := len(buf.slots) - 1; j >= buf.start; j-- {
		slot := &buf.slots[j]
		if slot.drop || len(slot.hashes) == 0 || &slot.hashes[0] != &entry[0] {
			continue
		}
		cp := w.headCopy(hashes)
		gen := buf.base + clamp.Uint64(j-buf.start)
		buf.total -= len(slot.hashes)
		slot.hashes = nil
		if j > buf.start {
			buf.slots = append(buf.slots, windowSlot{drop: true, dropGen: gen})
		}
		buf.push(cp, w.max)
		return
	}
}

// headCopy copies hashes as uint64, capped to max so matching still anchors at
// block 0.
func (w *recentWindow) headCopy(hashes []blockHash) []uint64 {
	if len(hashes) > w.max {
		hashes = hashes[:w.max]
	}
	cp := make([]uint64, len(hashes))
	for i, h := range hashes {
		cp[i] = uint64(h)
	}
	return cp
}

var emptyPrefixHashSet = &attrprefix.PrefixHashSet{}

// sequenced returns a shared immutable snapshot for endpointID.
func (w *recentWindow) sequenced(endpointID string) *attrprefix.PrefixHashSet {
	w.mu.RLock()
	buf := w.pending[endpointID]
	w.mu.RUnlock()
	if buf == nil {
		return emptyPrefixHashSet
	}
	buf.mu.Lock()
	defer buf.mu.Unlock()
	if buf.cached == nil {
		buf.cached = buf.buildSequenced()
	}
	return buf.cached
}

func (e *endpointWindow) buildSequenced() *attrprefix.PrefixHashSet {
	slots := e.slots[e.start:]
	set := &attrprefix.PrefixHashSet{Base: e.base}
	if len(slots) == 0 {
		return set
	}
	set.Prompts = make([][]uint64, 0, len(slots))
	for _, slot := range slots {
		if slot.drop {
			set.AppendRetract(slot.dropGen)
			continue
		}
		if len(slot.hashes) == 0 {
			set.AppendContent([]uint64{})
			continue
		}
		set.AppendContent(slot.hashes)
	}
	return set
}

// keySet returns the promptKey of each live content slot buffered for
// endpointID, encoding through scratch and returning the grown buffer for
// reuse. The caller owns the map. It is nil when the endpoint has no prompts.
// Only the outer slice is copied under the window's lock, so encoding does not
// block records of the same endpoint.
func (w *recentWindow) keySet(endpointID string, scratch []byte) (map[string]struct{}, []byte) {
	w.mu.RLock()
	buf := w.pending[endpointID]
	w.mu.RUnlock()
	var prompts [][]uint64
	if buf != nil {
		buf.mu.Lock()
		prompts = make([][]uint64, 0, len(buf.slots)-buf.start)
		for _, slot := range buf.slots[buf.start:] {
			if !withdrawnSlot(slot) {
				prompts = append(prompts, slot.hashes)
			}
		}
		buf.mu.Unlock()
	}
	if len(prompts) == 0 {
		return nil, scratch
	}
	longest := 0
	for _, p := range prompts {
		longest = max(longest, len(p))
	}
	scratch = slices.Grow(scratch[:0], 8+8*longest)
	keys := make(map[string]struct{}, len(prompts))
	for _, p := range prompts {
		scratch = appendPromptKeyUint64(scratch[:0], p)
		keys[string(scratch)] = struct{}{}
	}
	return keys, scratch
}

// forget drops the buffer for endpointID when the endpoint leaves the pool.
// minBase advances past the endpoint's tip so a recreated endpoint with the
// same ID does not reuse generations a peer still holds.
func (w *recentWindow) forget(endpointID string) {
	w.mu.Lock()
	defer w.mu.Unlock()
	if buf := w.pending[endpointID]; buf != nil {
		// The methods that append hold mu until they are done, so this tip is
		// final and reading it needs no window lock.
		w.minBase = max(w.minBase, buf.base+clamp.Uint64(len(buf.slots)-buf.start))
		delete(w.pending, endpointID)
	}
}

// removePrompt empties a matching prompt and appends a retraction of its
// generation, then trims. Hashes use the same head cap as record. A prompt
// already trimmed out is a no-op.
func (w *recentWindow) removePrompt(endpointID string, hashes []blockHash) {
	if len(hashes) == 0 {
		return
	}
	prompt := hashes
	if len(prompt) > w.max {
		prompt = prompt[:w.max]
	}
	w.mu.RLock()
	defer w.mu.RUnlock()
	buf := w.pending[endpointID]
	if buf == nil {
		return
	}
	buf.mu.Lock()
	defer buf.mu.Unlock()
	matched := false
	leading := true
	end := len(buf.slots)
	for j := buf.start; j < end; j++ {
		slot := &buf.slots[j]
		if withdrawnSlot(*slot) {
			continue
		}
		if !equalHashes(slot.hashes, prompt) {
			leading = false
			continue
		}
		gen := buf.base + clamp.Uint64(j-buf.start)
		buf.total -= len(slot.hashes)
		slot.hashes = nil
		if !leading {
			buf.slots = append(buf.slots, windowSlot{drop: true, dropGen: gen})
		}
		matched = true
	}
	if !matched {
		return
	}
	buf.trim(w.max)
}

func equalHashes(stored []uint64, prompt []blockHash) bool {
	if len(stored) != len(prompt) {
		return false
	}
	for i, h := range prompt {
		if stored[i] != uint64(h) {
			return false
		}
	}
	return true
}

// push appends prompt as the newest slot, then trims.
func (e *endpointWindow) push(prompt []uint64, max int) {
	e.slots = append(e.slots, windowSlot{hashes: prompt})
	e.total += len(prompt)
	e.trim(max)
}

// trim drops the oldest slots until the hash count and the slot count are each
// at most max, then drops a leading run of withdrawn slots. Those hold no
// hashes, so the hash cap alone does not bound them.
func (e *endpointWindow) trim(max int) {
	for e.total > max && len(e.slots)-e.start > 1 {
		e.dropFront()
	}
	for len(e.slots)-e.start > max {
		e.dropFront()
	}
	for len(e.slots)-e.start > 0 && withdrawnSlot(e.slots[e.start]) {
		e.dropFront()
	}
	e.compact()
	// Every append and withdrawal ends in trim, even without eviction.
	e.cached = nil
}

func (e *endpointWindow) dropFront() {
	slot := e.slots[e.start]
	if !slot.drop {
		e.total -= len(slot.hashes)
	}
	e.slots[e.start] = windowSlot{}
	e.start++
	e.base++
}

// compact moves the live slots to the front once the trimmed prefix is at
// least as long as the live part.
func (e *endpointWindow) compact() {
	live := len(e.slots) - e.start
	if e.start == 0 || e.start < live {
		return
	}
	n := copy(e.slots, e.slots[e.start:])
	clear(e.slots[n:])
	e.slots = e.slots[:n]
	e.start = 0
}

func withdrawnSlot(slot windowSlot) bool {
	return slot.drop || len(slot.hashes) == 0
}

func uint64sToBlockHashes(prompt []uint64) []blockHash {
	out := make([]blockHash, len(prompt))
	for i, h := range prompt {
		out[i] = blockHash(h)
	}
	return out
}

// promptKey identifies a prompt hash sequence for dedup. Length-prefixed so
// adjacent equal hashes from different prompts cannot collide.
func promptKey(hashes []blockHash) string {
	if len(hashes) == 0 {
		return ""
	}
	return string(appendPromptKey(make([]byte, 0, 8+8*len(hashes)), hashes))
}

// appendPromptKey appends the promptKey encoding of hashes to dst.
func appendPromptKey(dst []byte, hashes []blockHash) []byte {
	if len(hashes) == 0 {
		return dst
	}
	dst = binary.LittleEndian.AppendUint64(dst, uint64(len(hashes)))
	for _, h := range hashes {
		dst = binary.LittleEndian.AppendUint64(dst, uint64(h))
	}
	return dst
}

// appendPromptKeyUint64 appends the promptKey encoding of hashes to dst.
func appendPromptKeyUint64(dst []byte, hashes []uint64) []byte {
	if len(hashes) == 0 {
		return dst
	}
	dst = binary.LittleEndian.AppendUint64(dst, uint64(len(hashes)))
	for _, h := range hashes {
		dst = binary.LittleEndian.AppendUint64(dst, h)
	}
	return dst
}
