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
	"math/rand/v2"
	"slices"
	"strconv"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
)

func TestRecentWindowOwnsHashesAndSnapshots(t *testing.T) {
	w := newRecentWindow(4)
	hashes := []blockHash{1, 2}
	w.record("ep", hashes)
	hashes[0] = 99
	require.Equal(t, [][]blockHash{{1, 2}}, w.snapshot("ep"))

	snapshot := w.snapshot("ep")
	snapshot[0][0] = 88
	snapshot[0] = []blockHash{77}
	require.Equal(t, [][]blockHash{{1, 2}}, w.snapshot("ep"))

	snapshot = w.snapshot("ep")
	for i := range 20 {
		w.record("ep", []blockHash{blockHash(i + 3)})
	}
	w.removePrompt("ep", []blockHash{22})
	w.forget("ep")
	require.Equal(t, [][]blockHash{{1, 2}}, snapshot)
}

func TestRecentWindowRemoveDuplicatesAndContinue(t *testing.T) {
	w := newRecentWindow(6)
	w.record("ep", []blockHash{9, 9})
	w.record("ep", []blockHash{1, 2})
	w.record("ep", []blockHash{3})
	w.record("ep", []blockHash{1, 2})
	require.Equal(t, [][]blockHash{{1, 2}, {3}, {1, 2}}, w.snapshot("ep"))

	w.removePrompt("ep", []blockHash{1, 2})
	w.record("ep", []blockHash{4, 5, 6, 7, 8})
	require.Equal(t, [][]blockHash{{3}, {4, 5, 6, 7, 8}}, w.snapshot("ep"))
	w.record("ep", []blockHash{9})
	require.Equal(t, [][]blockHash{{4, 5, 6, 7, 8}, {9}}, w.snapshot("ep"))
	w.removePrompt("ep", []blockHash{4, 5, 6, 7, 8})
	w.removePrompt("ep", []blockHash{9})
	require.Nil(t, w.snapshot("ep"))
	w.record("ep", []blockHash{10, 11, 12, 13, 14, 15, 16})
	require.Equal(t, [][]blockHash{{10, 11, 12, 13, 14, 15}}, w.snapshot("ep"))
}

func TestRecentWindowReplaceAppendsNewestSlot(t *testing.T) {
	w := newRecentWindow(10)
	first := w.record("ep", []blockHash{1, 2})
	w.record("ep", []blockHash{3, 4})
	w.replace("ep", first, []blockHash{1, 2, 9})

	require.Equal(t, [][]blockHash{{3, 4}, {1, 2, 9}}, w.snapshot("ep"))
	set := w.sequenced("ep")
	require.Equal(t, uint64(1), set.SequenceBase(), "withdrawn oldest slot is trimmed")
	require.Equal(t, uint64(3), set.SequenceTip(), "replacing leading slot omits redundant retraction")
	require.Equal(t, 24, set.ElementSize(2), "one content slot for the replacement")

	// Replacing a non-leading slot keeps earlier generations and emits a retraction targeting it.
	w2 := newRecentWindow(10)
	w2.record("ep", []blockHash{1})
	mid := w2.record("ep", []blockHash{2})
	w2.record("ep", []blockHash{3})
	w2.replace("ep", mid, []blockHash{2, 9})
	set2 := w2.sequenced("ep")
	require.Equal(t, uint64(0), set2.SequenceBase())
	require.Equal(t, uint64(5), set2.SequenceTip())
	retract := set2.AppendElement(nil, 3)
	require.Len(t, retract, set2.ElementSize(3))
	require.Len(t, retract, 9)
	require.Equal(t, byte(0), retract[0])
	require.Equal(t, uint64(1), binary.LittleEndian.Uint64(retract[1:]))

	// Replacing the leading slot under a tight cap does not evict the remaining live slot.
	tight := newRecentWindow(2)
	lead := tight.record("ep", []blockHash{1})
	tight.record("ep", []blockHash{2})
	tight.replace("ep", lead, []blockHash{3})
	require.Equal(t, [][]blockHash{{2}, {3}}, tight.snapshot("ep"))
}

func TestRecentWindowReplaceIgnoresStaleEntries(t *testing.T) {
	w := newRecentWindow(10)
	w.record("ep", []blockHash{1, 2})
	other := w.record("ep", []blockHash{1, 2})

	// An equal prompt recorded since is a different entry.
	w.replace("ep", other, []blockHash{7})
	require.Equal(t, [][]blockHash{{1, 2}, {7}}, w.snapshot("ep"))
	w.replace("ep", other, []blockHash{8})
	require.Equal(t, [][]blockHash{{1, 2}, {7}}, w.snapshot("ep"), "a replaced entry is not replaced twice")

	// An entry withdrawn by removePrompt is not replaced.
	kept := w.record("ep", []blockHash{6})
	w.removePrompt("ep", []blockHash{6})
	w.replace("ep", kept, []blockHash{10})
	w.replace("ep", nil, []blockHash{10})
	w.replace("ep", other, nil)
	w.replace("unknown", other, []blockHash{10})
	require.Equal(t, [][]blockHash{{1, 2}, {7}}, w.snapshot("ep"))

	// An entry trimmed out of the window is not resurrected.
	small := newRecentWindow(3)
	old := small.record("ep", []blockHash{1, 2})
	small.record("ep", []blockHash{3, 4})
	small.replace("ep", old, []blockHash{9})
	require.Equal(t, [][]blockHash{{3, 4}}, small.snapshot("ep"))
}

func TestRecentWindowReplaceKeepsHandleAcrossCompaction(t *testing.T) {
	w := newRecentWindow(64)
	entries := make([][]uint64, 0, 200)
	for i := range 200 {
		entries = append(entries, w.record("ep", []blockHash{blockHash(i)}))
	}
	last := entries[len(entries)-1]
	w.replace("ep", last, []blockHash{1000})
	snap := w.snapshot("ep")
	require.Equal(t, []blockHash{1000}, snap[len(snap)-1])
	require.NotContains(t, snap, []blockHash{199}, "the replaced prompt is withdrawn")
}

func advancePeer(t *testing.T, peer fwkdl.SequencedValue, set *attrprefix.PrefixHashSet) fwkdl.SequencedValue {
	t.Helper()
	from := set.SequenceBase()
	if peer != nil {
		from = max(from, peer.SequenceTip())
	}
	var elems [][]byte
	for gen := from; gen < set.SequenceTip(); gen++ {
		elem := set.AppendElement(nil, gen)
		require.Len(t, elem, set.ElementSize(gen), "ElementSize disagrees with AppendElement at gen %d", gen)
		elems = append(elems, elem)
	}
	var err error
	if peer == nil {
		peer, err = (&attrprefix.PrefixHashSet{}).NewSequence(set.SequenceBase(), elems)
	} else {
		peer, err = peer.Advance(set.SequenceBase(), elems)
	}
	require.NoError(t, err)
	return peer
}

func peerVisible(peer fwkdl.SequencedValue) [][]blockHash {
	var got [][]blockHash
	for _, prompt := range peer.(*attrprefix.PrefixHashSet).Prompts {
		if len(prompt) > 0 {
			got = append(got, uint64sToBlockHashes(prompt))
		}
	}
	return got
}

func TestRecentWindowReplaceStreamMatchesSnapshot(t *testing.T) {
	w := newRecentWindow(8)
	entries := make([][]uint64, 0, 40)
	var peer fwkdl.SequencedValue
	for i := range 40 {
		entries = append(entries, w.record("ep", []blockHash{blockHash(i), blockHash(i + 100)}))
		peer = advancePeer(t, peer, w.sequenced("ep"))
		require.Equal(t, w.snapshot("ep"), peerVisible(peer), "step %d after record", i)

		if i%3 == 0 {
			w.replace("ep", entries[i], []blockHash{blockHash(i), blockHash(i + 100), blockHash(i + 200)})
			peer = advancePeer(t, peer, w.sequenced("ep"))
			require.Equal(t, w.snapshot("ep"), peerVisible(peer), "step %d after replace", i)
		}
		if i%5 == 0 {
			w.removePrompt("ep", []blockHash{blockHash(i), blockHash(i + 100)})
			peer = advancePeer(t, peer, w.sequenced("ep"))
			require.Equal(t, w.snapshot("ep"), peerVisible(peer), "step %d after remove", i)
		}
	}

	// Verify retraction target generation when buf.base > 0 and buf.start > 0.
	w2 := newRecentWindow(6)
	w2.record("ep", []blockHash{1})
	w2.record("ep", []blockHash{2})
	e3 := w2.record("ep", []blockHash{3})
	w2.record("ep", []blockHash{4})
	w2.removePrompt("ep", []blockHash{1}) // advances base=1, start=1 (below compaction threshold)
	buf := w2.pending["ep"]
	require.Greater(t, buf.base, uint64(0))
	require.Greater(t, buf.start, 0)

	peer2 := advancePeer(t, nil, w2.sequenced("ep"))
	require.Equal(t, w2.snapshot("ep"), peerVisible(peer2))

	// e3 sits at gen 2; replacing it must retract gen 2 specifically.
	w2.replace("ep", e3, []blockHash{30})
	set2 := w2.sequenced("ep")
	retractGen := set2.SequenceTip() - 2
	retractElem := set2.AppendElement(nil, retractGen)
	require.Len(t, retractElem, set2.ElementSize(retractGen))
	require.Len(t, retractElem, 9)
	require.Equal(t, byte(0), retractElem[0])
	require.Equal(t, uint64(2), binary.LittleEndian.Uint64(retractElem[1:]))
	peer2 = advancePeer(t, peer2, set2)
	require.Equal(t, w2.snapshot("ep"), peerVisible(peer2))

	// Removing {4} (gen 3) must retract gen 3 specifically.
	w2.removePrompt("ep", []blockHash{4})
	set3 := w2.sequenced("ep")
	rmRetract := set3.AppendElement(nil, set3.SequenceTip()-1)
	require.Len(t, rmRetract, 9)
	require.Equal(t, byte(0), rmRetract[0])
	require.Equal(t, uint64(3), binary.LittleEndian.Uint64(rmRetract[1:]))
	peer2 = advancePeer(t, peer2, set3)
	require.Equal(t, w2.snapshot("ep"), peerVisible(peer2))
}

func TestRecentWindowMatchesReference(t *testing.T) {
	for _, budget := range []int{1, 2, 3, 7, 32} {
		t.Run(strconv.Itoa(budget), func(t *testing.T) {
			w := newRecentWindow(budget)
			want := make(map[string]*referenceWindow)
			type handle struct {
				entry []uint64
				id    int
			}
			handles := make(map[string][]handle)
			rng := rand.New(rand.NewPCG(1, uint64(budget)))
			endpoints := []string{"ep-a", "ep-b", "ep-c"}
			for step := range 4000 {
				id := endpoints[rng.IntN(len(endpoints))]
				hashes := make([]blockHash, rng.IntN(2*budget+1))
				for i := range hashes {
					hashes[i] = blockHash(rng.Uint64N(4))
				}
				switch rng.IntN(10) {
				case 0:
					w.forget(id)
					delete(want, id)
					delete(handles, id)
				case 4, 5:
					// Replace a random earlier entry, which may be trimmed or withdrawn by now.
					if hs := handles[id]; len(hs) > 0 {
						h := hs[rng.IntN(len(hs))]
						w.replace(id, h.entry, hashes)
						referenceOf(want, id).replace(h.id, hashes, budget)
					}
				case 1, 2, 3:
					// Also withdraw known records, including duplicate sequences.
					if visible := want[id].visible(); len(visible) > 0 && rng.IntN(2) == 0 {
						hashes = slices.Clone(visible[rng.IntN(len(visible))])
					}
					w.removePrompt(id, hashes)
					referenceOf(want, id).remove(hashes, budget)
				default:
					entry := w.record(id, hashes)
					refID := referenceOf(want, id).record(hashes, budget)
					if len(entry) > 0 {
						handles[id] = append(handles[id], handle{entry: entry, id: refID})
					}
				}
				for _, endpoint := range endpoints {
					got := w.snapshot(endpoint)
					expected := want[endpoint].visible()
					if len(expected) == 0 {
						require.Nil(t, got, "step %d endpoint %s", step, endpoint)
					} else {
						require.Equal(t, expected, got, "step %d endpoint %s", step, endpoint)
					}
				}
			}
		})
	}
}

// referenceSlot is one element in referenceWindow. A drop slot is a retraction.
// Empty hashes are a withdrawn prompt.
type referenceSlot struct {
	hashes []blockHash
	drop   bool
	id     int
}

// referenceWindow models recentWindow independently: the same integer is the
// hash budget and the slot budget. A withdrawal keeps its slot and appends a
// retraction, and both count toward the slot budget.
type referenceWindow struct {
	slots  []referenceSlot
	total  int
	nextID int
}

func referenceOf(windows map[string]*referenceWindow, id string) *referenceWindow {
	w := windows[id]
	if w == nil {
		w = &referenceWindow{}
		windows[id] = w
	}
	return w
}

func (w *referenceWindow) visible() [][]blockHash {
	if w == nil {
		return nil
	}
	var out [][]blockHash
	for _, slot := range w.slots {
		if slot.drop || len(slot.hashes) == 0 {
			continue
		}
		out = append(out, slot.hashes)
	}
	return out
}

// record returns the id of the appended slot, or 0 for an empty prompt.
func (w *referenceWindow) record(hashes []blockHash, budget int) int {
	if len(hashes) == 0 {
		return 0
	}
	prompt := hashes
	if len(prompt) > budget {
		prompt = prompt[:budget]
	}
	cp := slices.Clone(prompt)
	w.nextID++
	id := w.nextID
	w.slots = append(w.slots, referenceSlot{hashes: cp, id: id})
	w.total += len(cp)
	w.trim(budget)
	return id
}

// replace withdraws the slot with the given id and appends a retraction and
// the new prompt. It is a no-op when the slot is gone or already withdrawn.
func (w *referenceWindow) replace(id int, hashes []blockHash, budget int) {
	if id == 0 || len(hashes) == 0 {
		return
	}
	for i := range w.slots {
		slot := &w.slots[i]
		if slot.drop || slot.id != id || len(slot.hashes) == 0 {
			continue
		}
		prompt := hashes
		if len(prompt) > budget {
			prompt = prompt[:budget]
		}
		cp := slices.Clone(prompt)
		w.total -= len(slot.hashes)
		slot.hashes = nil
		w.nextID++
		if i > 0 {
			w.slots = append(w.slots, referenceSlot{drop: true})
		}
		w.slots = append(w.slots, referenceSlot{hashes: cp, id: w.nextID})
		w.total += len(cp)
		w.trim(budget)
		return
	}
}

func (w *referenceWindow) remove(hashes []blockHash, budget int) {
	if len(hashes) == 0 {
		return
	}
	prompt := hashes
	if len(prompt) > budget {
		prompt = prompt[:budget]
	}
	matched := false
	leading := true
	n := len(w.slots)
	for i := 0; i < n; i++ {
		slot := &w.slots[i]
		if slot.drop || len(slot.hashes) == 0 {
			continue
		}
		if !slices.Equal(slot.hashes, prompt) {
			leading = false
			continue
		}
		w.total -= len(slot.hashes)
		slot.hashes = nil
		if !leading {
			w.slots = append(w.slots, referenceSlot{drop: true})
		}
		matched = true
	}
	if !matched {
		return
	}
	w.trim(budget)
}

func (w *referenceWindow) trim(budget int) {
	for w.total > budget && len(w.slots) > 1 {
		w.dropFront()
	}
	for len(w.slots) > budget {
		w.dropFront()
	}
	for len(w.slots) > 0 && (w.slots[0].drop || len(w.slots[0].hashes) == 0) {
		w.dropFront()
	}
}

func (w *referenceWindow) dropFront() {
	if !w.slots[0].drop {
		w.total -= len(w.slots[0].hashes)
	}
	w.slots = w.slots[1:]
}

func TestRecentWindowConcurrentAccess(t *testing.T) {
	w := newRecentWindow(32)
	var wg sync.WaitGroup
	for worker := range 4 {
		wg.Go(func() {
			id := strconv.Itoa(worker)
			for i := range 200 {
				hashes := []blockHash{blockHash(i), blockHash(i + 1)}
				w.record(id, hashes)
				w.record("shared", hashes)
				w.snapshot("shared")
				w.sequenced("shared")
				w.removePrompt("shared", hashes)
				if i%7 == 0 {
					w.forget("shared")
				}
			}
		})
	}
	wg.Wait()
	for worker := range 4 {
		require.Equal(t, 16, len(w.snapshot(strconv.Itoa(worker))))
	}
	total := 0
	for _, p := range w.snapshot("shared") {
		total += len(p)
	}
	require.LessOrEqual(t, total, w.max)
}

func TestRecentWindowConcurrentFirstRecords(t *testing.T) {
	const records = 64
	w := newRecentWindow(records)
	var started, recorded sync.WaitGroup
	started.Add(records)
	// Unlocking mu releases the waiting records together, so several of them
	// find the endpoint missing.
	w.mu.Lock()
	for i := range records {
		recorded.Go(func() {
			started.Done()
			w.record("ep", []blockHash{blockHash(i)})
		})
	}
	started.Wait()
	w.mu.Unlock()
	recorded.Wait()
	require.Len(t, w.snapshot("ep"), records)
}

func TestRecentWindowEndpointsDoNotBlockEachOther(t *testing.T) {
	w := newRecentWindow(8)
	w.record("busy", []blockHash{1})
	entry := w.record("other", []blockHash{2})

	// Hold what a record on busy holds while it appends.
	w.mu.RLock()
	defer w.mu.RUnlock()
	busy := w.pending["busy"]
	busy.mu.Lock()
	defer busy.mu.Unlock()

	requireCompletes(t, func() {
		w.record("other", []blockHash{3})
		w.replace("other", entry, []blockHash{4})
		w.removePrompt("other", []blockHash{3})
		w.keySet("other", nil)
		w.sequenced("other")
	})
}

func TestRecentWindowCopyDoesNotBlockEndpointChanges(t *testing.T) {
	const copies = 16
	w := newRecentWindow(8)
	w.record("copied", []blockHash{1})
	w.record("removed", []blockHash{2})

	// Every copy waits for this lock, holding whatever else it holds.
	copied := w.pending["copied"]
	copied.mu.Lock()
	defer copied.mu.Unlock()
	var started sync.WaitGroup
	started.Add(2 * copies)
	for range copies {
		go func() {
			started.Done()
			w.sequenced("copied")
		}()
		go func() {
			started.Done()
			w.keySet("copied", nil)
		}()
	}
	started.Wait()

	requireCompletes(t, func() {
		w.record("added", []blockHash{3})
		w.forget("removed")
	})
}

// requireCompletes fails the test when work does not return.
func requireCompletes(t *testing.T, work func()) {
	t.Helper()
	done := make(chan struct{})
	go func() {
		defer close(done)
		work()
	}()
	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("blocked by the window of another endpoint")
	}
}

func BenchmarkRecentWindowRecord(b *testing.B) {
	for _, promptHashes := range []int{1, 64} {
		for _, budget := range []int{256, 4096, defaultLRUCapacityPerServer} {
			b.Run("hashes="+strconv.Itoa(promptHashes)+"/budget="+strconv.Itoa(budget), func(b *testing.B) {
				w := newRecentWindow(budget)
				hashes := make([]blockHash, promptHashes)
				for i := range hashes {
					hashes[i] = blockHash(i)
				}
				for range budget / promptHashes {
					w.record("ep", hashes)
				}
				b.ReportAllocs()
				b.ResetTimer()
				for b.Loop() {
					w.record("ep", hashes)
				}
			})
		}
	}
}

// BenchmarkRecentWindowRecordThenReplace measures a request that is recorded at
// admission and replaced at completion, with a full window behind it.
func BenchmarkRecentWindowRecordThenReplace(b *testing.B) {
	for _, promptHashes := range []int{1, 64} {
		b.Run("hashes="+strconv.Itoa(promptHashes), func(b *testing.B) {
			w := newRecentWindow(defaultLRUCapacityPerServer)
			hashes := make([]blockHash, promptHashes)
			for i := range hashes {
				hashes[i] = blockHash(i)
			}
			for range defaultLRUCapacityPerServer / promptHashes {
				w.record("ep", hashes)
			}
			b.ReportAllocs()
			b.ResetTimer()
			for b.Loop() {
				w.replace("ep", w.record("ep", hashes), hashes)
			}
		})
	}
}

func BenchmarkRecentWindowRecordAndSnapshot(b *testing.B) {
	for _, budget := range []int{256, 4096} {
		b.Run(strconv.Itoa(budget), func(b *testing.B) {
			w := newRecentWindow(budget)
			hashes := []blockHash{1}
			for range budget {
				w.record("ep", hashes)
			}
			b.ReportAllocs()
			b.ResetTimer()
			b.RunParallel(func(pb *testing.PB) {
				for pb.Next() {
					w.record("ep", hashes)
					w.snapshot("ep")
				}
			})
		})
	}
}

// keySetOf is keySet without a caller-supplied buffer.
func keySetOf(w *recentWindow, endpointID string) map[string]struct{} {
	keys, _ := w.keySet(endpointID, nil)
	return keys
}

// snapshot returns a deep copy of pending prompts for endpointID without clearing.
func (w *recentWindow) snapshot(endpointID string) [][]blockHash {
	w.mu.Lock()
	defer w.mu.Unlock()
	buf := w.pending[endpointID]
	if buf == nil {
		return nil
	}
	live := make([][]blockHash, 0, len(buf.slots)-buf.start)
	for _, slot := range buf.slots[buf.start:] {
		if !withdrawnSlot(slot) {
			live = append(live, uint64sToBlockHashes(slot.hashes))
		}
	}
	if len(live) == 0 {
		return nil
	}
	return live
}

func copyPromptHashes(prompts [][]uint64) [][]uint64 {
	if len(prompts) == 0 {
		return nil
	}
	out := make([][]uint64, len(prompts))
	for i, p := range prompts {
		cp := make([]uint64, len(p))
		copy(cp, p)
		out[i] = cp
	}
	return out
}

// Guards the stored-prompt invariant documented on recentWindow.
func TestRecentWindowNeverModifiesStoredPrompts(t *testing.T) {
	w := newRecentWindow(12)
	entries := make([][]uint64, 6)
	for i := range entries {
		entries[i] = w.record("ep", []blockHash{blockHash(10 * i), blockHash(10*i + 1)})
	}
	buf := w.pending["ep"]
	held := make([][]uint64, 0, len(buf.slots)-buf.start)
	for _, slot := range buf.slots[buf.start:] {
		if !slot.drop {
			held = append(held, slot.hashes)
		}
	}
	want := copyPromptHashes(held)

	w.replace("ep", entries[2], []blockHash{70, 71, 72})
	w.removePrompt("ep", []blockHash{30, 31})
	// Enough records to evict every held prompt and compact the outer slice.
	for i := range 40 {
		w.record("ep", []blockHash{blockHash(100 + i), blockHash(200 + i)})
	}
	w.record("ep", make([]blockHash, 50))
	w.forget("ep")

	require.Equal(t, want, held)
}

func TestRecentWindowKeySetConcurrentWithWrites(t *testing.T) {
	w := newRecentWindow(64)
	var wg sync.WaitGroup
	for worker := range 4 {
		wg.Go(func() {
			for i := range 300 {
				hashes := []blockHash{blockHash(i), blockHash(worker)}
				entry := w.record("ep", hashes)
				if i%5 == 0 {
					w.replace("ep", entry, []blockHash{blockHash(i), 1, 2})
				}
				if i%7 == 0 {
					w.removePrompt("ep", hashes)
				}
				if i%50 == 0 {
					w.forget("ep")
				}
			}
		})
	}
	// The reader runs until the writers finish, so the race detector sees both
	// read paths against every kind of write.
	var written atomic.Bool
	var reader sync.WaitGroup
	reader.Go(func() {
		for !written.Load() {
			keySetOf(w, "ep")
			w.sequenced("ep")
		}
	})
	wg.Wait()
	written.Store(true)
	reader.Wait()

	want := map[string]struct{}{}
	for _, prompt := range w.snapshot("ep") {
		want[promptKey(prompt)] = struct{}{}
	}
	got := keySetOf(w, "ep")
	require.Len(t, got, len(want))
	for key := range want {
		require.Contains(t, got, key)
	}
}

// BenchmarkRecentWindowRecordDuringKeySet measures record on one endpoint while
// another goroutine keeps building the key set of a full default window on a
// different endpoint.
func BenchmarkRecentWindowRecordDuringKeySet(b *testing.B) {
	w := newRecentWindow(defaultLRUCapacityPerServer)
	const prompts = 4
	prompt := make([]blockHash, defaultLRUCapacityPerServer/prompts)
	for i := range prompt {
		prompt[i] = blockHash(i + 1)
	}
	for range prompts {
		w.record("full", prompt)
	}

	var scratch []byte
	benchmarkRecordDuring(b, w, func() { _, scratch = w.keySet("full", scratch) })
}

// BenchmarkRecentWindowRecordDuringPublish measures record on one endpoint while
// another goroutine keeps reading the value the cross-replica publisher sends
// for a full default window of one-block prompts on a different endpoint.
func BenchmarkRecentWindowRecordDuringPublish(b *testing.B) {
	w := newRecentWindow(defaultLRUCapacityPerServer)
	for range defaultLRUCapacityPerServer {
		w.record("full", []blockHash{1})
	}

	benchmarkRecordDuring(b, w, func() { w.sequenced("full") })
}

// benchmarkRecordDuring measures record on an endpoint of its own while another
// goroutine keeps calling read.
func benchmarkRecordDuring(b *testing.B, w *recentWindow, read func()) {
	stop := make(chan struct{})
	var wg sync.WaitGroup
	wg.Go(func() {
		for {
			select {
			case <-stop:
				return
			default:
				read()
			}
		}
	})

	hashes := []blockHash{1}
	for b.Loop() {
		w.record("other", hashes)
	}
	close(stop)
	wg.Wait()
}

func TestRecentWindowKeySetMatchesPromptKey(t *testing.T) {
	w := newRecentWindow(8)
	require.Nil(t, keySetOf(w, "missing"))

	w.record("ep", []blockHash{1, 2})
	w.record("ep", []blockHash{3})
	w.record("ep", []blockHash{1, 2})
	w.record("other", []blockHash{9})

	keysOf := func(id string) map[string]struct{} {
		want := map[string]struct{}{}
		for _, prompt := range w.snapshot(id) {
			want[promptKey(prompt)] = struct{}{}
		}
		return want
	}
	// Two copies of {1, 2} and one {3}: different lengths, and the duplicate
	// collapses to one key. The other endpoint stays out of this set.
	got, buf := w.keySet("ep", nil)
	require.Equal(t, keysOf("ep"), got)
	require.Len(t, got, 2)
	_, other := got[promptKey([]blockHash{9})]
	require.False(t, other)

	// A buffer reused for another endpoint must not change keys already stored.
	otherKeys, _ := w.keySet("other", buf)
	require.Equal(t, map[string]struct{}{promptKey([]blockHash{9}): {}}, otherKeys)
	require.Equal(t, keysOf("ep"), got)

	// Longer than the window, so the stored entry is head-capped and the
	// earlier prompts are evicted.
	w.record("ep", []blockHash{4, 5, 6, 7, 8, 9, 10, 11, 12, 13})
	require.Equal(t, keysOf("ep"), keySetOf(w, "ep"))
	require.Equal(t, [][]blockHash{{4, 5, 6, 7, 8, 9, 10, 11}}, w.snapshot("ep"))

	w.forget("ep")
	require.Nil(t, keySetOf(w, "ep"))
}
