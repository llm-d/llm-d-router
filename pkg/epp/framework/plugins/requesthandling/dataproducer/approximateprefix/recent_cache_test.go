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
	"bytes"
	"encoding/gob"
	"sync"
	"testing"

	"github.com/stretchr/testify/require"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
)

func TestRecentWindowSequencedReuseAndCloneIsolation(t *testing.T) {
	w := newRecentWindow(4)
	w.record("ep", []blockHash{1, 2})
	for _, id := range []string{"ep", "missing"} {
		set := w.sequenced(id)
		require.Same(t, set, w.sequenced(id))
		require.Zero(t, testing.AllocsPerRun(100, func() { w.sequenced(id) }))
	}
	set := w.sequenced("ep")
	clone := set.Clone().(*attrprefix.PrefixHashSet)
	require.NotSame(t, set, clone)
	clone.Prompts[0][0] = 42
	clone.Prompts[0] = nil
	clone.Base++
	clone.AppendRetract(0)
	require.Same(t, set, w.sequenced("ep"))
	require.Zero(t, set.Base)
	require.Equal(t, [][]uint64{{1, 2}}, set.Prompts)
}

func TestRecentWindowSequencedInvalidation(t *testing.T) {
	for _, tc := range []struct {
		name     string
		budget   int
		index    int
		wantBase uint64
		want     [][]uint64
	}{
		{"record_appends_prompt", 4, -1, 0, [][]uint64{{1}, {2}, {3}}},
		{"record_trims_oldest", 2, -1, 1, [][]uint64{{2}, {3}}},
		{"replace_leading_slot", 4, 0, 1, [][]uint64{{2}, {3}}},
		{"replace_non_leading_slot", 4, 1, 0, [][]uint64{{1}, {}, nil, {3}}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			w := newRecentWindow(tc.budget)
			entries := [][]uint64{w.record("ep", []blockHash{1}), w.record("ep", []blockHash{2})}
			before := w.sequenced("ep")
			if tc.index < 0 {
				w.record("ep", []blockHash{3})
			} else {
				w.replace("ep", entries[tc.index], []blockHash{3})
			}
			after := w.sequenced("ep")
			require.NotSame(t, before, after)
			require.Equal(t, tc.wantBase, after.Base)
			require.Equal(t, tc.want, after.Prompts)
			require.Equal(t, [][]uint64{{1}, {2}}, before.Prompts)
			require.Same(t, after, w.sequenced("ep"))
		})
	}
	t.Run("remove_prompt_leading_and_non_leading", func(t *testing.T) {
		w := newRecentWindow(4)
		w.record("ep", []blockHash{1})
		w.record("ep", []blockHash{2})
		before := w.sequenced("ep")
		w.removePrompt("ep", []blockHash{2})
		after := w.sequenced("ep")
		require.NotSame(t, before, after)
		require.Equal(t, [][]uint64{{1}, {}, nil}, after.Prompts)
		require.Equal(t, 9, after.ElementSize(2))
		w.removePrompt("ep", []blockHash{1})
		empty := w.sequenced("ep")
		require.NotSame(t, after, empty)
		require.Nil(t, empty.Prompts)
		require.Equal(t, after.SequenceTip(), empty.Base)
		require.Same(t, empty, w.sequenced("ep"))
	})
	t.Run("noop_mutations_preserve_cache", func(t *testing.T) {
		w := newRecentWindow(1)
		stale := w.record("ep", []blockHash{1})
		entry := w.record("ep", []blockHash{1})
		before := w.sequenced("ep")
		w.record("ep", nil)
		w.replace("ep", stale, []blockHash{2})
		w.replace("ep", entry, nil)
		w.replace("ep", nil, []blockHash{2})
		w.replace("missing", entry, []blockHash{2})
		w.removePrompt("ep", nil)
		w.removePrompt("ep", []blockHash{2})
		require.Same(t, before, w.sequenced("ep"))
	})
	t.Run("forget_and_recreate_advances_min_base", func(t *testing.T) {
		w := newRecentWindow(1)
		w.record("ep", []blockHash{1})
		before := w.sequenced("ep")
		w.forget("ep")
		require.Same(t, w.sequenced("missing"), w.sequenced("ep"))
		require.Equal(t, &attrprefix.PrefixHashSet{}, w.sequenced("ep"))
		w.record("ep", []blockHash{2})
		after := w.sequenced("ep")
		require.GreaterOrEqual(t, after.Base, before.SequenceTip())
		require.Equal(t, [][]uint64{{2}}, after.Prompts)
	})
}

func TestRecentWindowSequencedConcurrentReadsAndWrites(t *testing.T) {
	w := newRecentWindow(16)
	w.record("ep", []blockHash{1})
	var wg sync.WaitGroup
	for i := range 4 {
		wg.Go(func() {
			for j := range 100 {
				entry := w.record("ep", []blockHash{blockHash(i)})
				w.replace("ep", entry, []blockHash{5})
				w.removePrompt("ep", []blockHash{5})
				if j%10 == 0 {
					w.forget("ep")
				}
			}
		})
		wg.Go(func() {
			for range 100 {
				set := w.sequenced("ep")
				clone := set.Clone().(*attrprefix.PrefixHashSet)
				if clone.ContentDigest() != set.ContentDigest() {
					t.Error("snapshot digest changed")
				}
				for gen := set.Base; gen < set.SequenceTip(); gen++ {
					elem := set.AppendElement(nil, gen)
					if len(elem) != set.ElementSize(gen) || !bytes.Equal(elem, clone.AppendElement(nil, gen)) {
						t.Error("snapshot element changed")
					}
				}
			}
		})
	}
	wg.Wait()
	set := w.sequenced("ep")
	require.Same(t, set, w.sequenced("ep"))
	require.Equal(t, w.snapshot("ep"), peerVisible(set))
}

func TestReplicationFullVsIncrementalParity(t *testing.T) {
	p := &dataProducer{recent: newRecentWindow(6), config: defaultConfig, syncCrossReplicaState: true}
	spec := p.CrossReplicaState()
	var peer fwkdl.SequencedValue
	tick := func() {
		t.Helper()
		set := spec.Read("ep").(*attrprefix.PrefixHashSet)
		require.Same(t, set, spec.Read("ep"))
		var buf bytes.Buffer
		require.NoError(t, gob.NewEncoder(&buf).Encode(set))
		var full *attrprefix.PrefixHashSet
		require.NoError(t, gob.NewDecoder(&buf).Decode(&full))

		if peer != nil && (set.Base < peer.SequenceBase() || set.SequenceTip() < peer.SequenceTip()) {
			peer = nil
		}
		peer = advancePeer(t, peer, set)
		require.Equal(t, full.Base, peer.SequenceBase())
		require.Equal(t, full.SequenceTip(), peer.SequenceTip())
		require.Equal(t, p.recent.snapshot("ep"), peerVisible(full))
		require.Equal(t, peerVisible(full), peerVisible(peer))
		local := &attrprefix.PrefixHashSet{Prompts: [][]uint64{{9}}}
		require.Equal(t, spec.Aggregate([]any{local, full}), spec.Aggregate([]any{local, peer}))
	}
	first := p.recent.record("ep", []blockHash{1})
	tick()
	tick()
	second := p.recent.record("ep", []blockHash{2})
	tick()
	p.recent.replace("ep", second, []blockHash{3})
	tick()
	p.recent.replace("ep", first, []blockHash{4})
	tick()
	p.recent.removePrompt("ep", []blockHash{4})
	tick()
	p.recent.record("ep", []blockHash{5, 6, 7, 8, 9, 10})
	tick()
	p.recent.forget("ep")
	tick()
	p.recent.record("ep", []blockHash{11})
	tick()
}
