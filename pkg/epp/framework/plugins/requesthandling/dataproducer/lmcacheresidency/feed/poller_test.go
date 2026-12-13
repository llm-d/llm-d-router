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

package feed

import (
	"context"
	"errors"
	"fmt"
	"testing"
	"time"

	"github.com/go-logr/logr"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/lmcacheresidency/coord"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/lmcacheresidency/index"
	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
)

type fakeSource struct {
	keys  *coord.KeysSnapshot
	inst  []coord.Instance
	fail  bool
	calls int
	// count, when set, is the key count of the directory; else keys.Total.
	count  *int
	counts int
}

func (f *fakeSource) Keys(context.Context) (*coord.KeysSnapshot, error) {
	f.calls++
	if f.fail {
		return nil, errors.New("down")
	}
	return f.keys, nil
}
func (f *fakeSource) KeyCount(context.Context) (int, error) {
	f.counts++
	if f.fail {
		return 0, errors.New("down")
	}
	if f.count != nil {
		return *f.count, nil
	}
	return f.keys.Total, nil
}
func (f *fakeSource) Instances(context.Context) ([]coord.Instance, error) {
	if f.fail {
		return nil, errors.New("down")
	}
	return f.inst, nil
}

func TestPollerLoadsSnapshotAndInstances(t *testing.T) {
	hex := "00" + "11" + "22" + "33" + "44" + "55" + "66" + "77" + "88" + "99" + "aa" + "bb" + "cc" + "dd" + "ee" + "ff" +
		"00" + "11" + "22" + "33" + "44" + "55" + "66" + "77" + "88" + "99" + "aa" + "bb" + "cc" + "dd" + "ee" + "ff"
	src := &fakeSource{
		keys: &coord.KeysSnapshot{Total: 1, Keys: []coord.KeyPlacements{{
			Key:        coord.ObjectKey{ChunkHashHex: hex, ModelName: "m", KVRank: 0x01000100},
			Placements: []coord.Placement{{InstanceID: "ns:e:n1", Incarnation: 3, Tier: coord.TierL1, Backend: "dram", SizeBytes: 7}},
		}}},
		inst: []coord.Instance{{InstanceID: "ns:e:n1", IP: "10.0.0.9"}},
	}
	ix := newIndex(t)
	p := NewPoller(src, ix, 0, logr.Discard())
	if err := p.LoadOnce(t.Context()); err != nil {
		t.Fatal(err)
	}
	if p.Loads() != 1 || p.Failures() != 0 || p.LastOK().IsZero() {
		t.Fatalf("counters: loads=%d failures=%d lastOK=%v", p.Loads(), p.Failures(), p.LastOK())
	}
	if st := ix.Stats(); st.Keys != 1 || st.Servers != 1 {
		t.Fatalf("index stats %+v", st)
	}
	if s := ix.Server("ns:e:n1"); s == nil || s.IP != "10.0.0.9" || s.Node != "n1" || s.Incarnation != 3 {
		t.Fatalf("server state %+v", s)
	}

	src.fail = true
	if err := p.LoadOnce(t.Context()); err == nil || p.Failures() != 1 {
		t.Fatal("failure must be counted and returned")
	}
	if st := ix.Stats(); st.Keys != 1 {
		t.Fatal("a failed load must keep the last good snapshot")
	}
}

func TestPollerRunStopsWithContext(t *testing.T) {
	src := &fakeSource{keys: &coord.KeysSnapshot{}, inst: nil}
	ix := newIndex(t)
	p := NewPoller(src, ix, 5*time.Millisecond, logr.Discard())
	ctx, cancel := context.WithTimeout(t.Context(), 40*time.Millisecond)
	defer cancel()
	p.Run(ctx)
	if p.Loads() < 2 {
		t.Fatalf("expected repeated loads, got %d", p.Loads())
	}
}

func snapshotOf(n int) *coord.KeysSnapshot {
	s := &coord.KeysSnapshot{Total: n}
	for i := 0; i < n; i++ {
		hex := fmt.Sprintf("%064x", i+1)
		s.Keys = append(s.Keys, coord.KeyPlacements{
			Key:        coord.ObjectKey{ChunkHashHex: hex, ModelName: "m", KVRank: 0x01000100},
			Placements: []coord.Placement{{InstanceID: "ns:e:n1", Incarnation: 1, Tier: coord.TierL1, Backend: "dram", SizeBytes: 7}},
		})
	}
	return s
}

func eventOf(seq int64, kind coord.EventType, i int) coord.EventBatch {
	return coord.EventBatch{InstanceID: "ns:e:n1", Incarnation: 1, Seq: seq, EventType: kind, Tier: coord.TierL1, Backend: "dram",
		Entries: []coord.EventEntry{{Key: coord.ObjectKey{ChunkHashHex: fmt.Sprintf("%064x", i+1), ModelName: "m", KVRank: 0x01000100}, SizeBytes: 7}}}
}

// In on-demand mode the full read is done only for a reason.
func TestPollerOnDemandReadsOnlyForAReason(t *testing.T) {
	ctx := t.Context()
	src := &fakeSource{keys: snapshotOf(200)}
	ix := newIndex(t)
	p := NewPoller(src, ix, 0, logr.Discard())
	now := time.Unix(1000, 0)
	p.now = func() time.Time { return now }
	p.SetOnDemand(10*time.Minute, 0.01)
	step := func(want string) {
		t.Helper()
		before := src.calls
		got, err := p.CheckAndLoad(ctx)
		if err != nil || got != want {
			t.Fatalf("reason = %q, err = %v, want %q", got, err, want)
		}
		if read := src.calls > before; read != (want != "") {
			t.Fatalf("full read = %v for reason %q", read, want)
		}
	}

	step(ReasonNoSnapshot) // nothing loaded yet
	step("")               // index and directory agree

	// the stream is ahead of the directory by 2 keys of 200: in the tolerance
	ix.ApplyBatch(eventOf(1, coord.EventStore, 200))
	ix.ApplyBatch(eventOf(2, coord.EventStore, 201))
	step("")

	// events were lost with no gap in the sequence: the counts are different
	src.keys = snapshotOf(230)
	step(ReasonKeyCount)
	step("")

	// a coordinator restart empties the directory
	src.keys = snapshotOf(0)
	step(ReasonKeyCount)
	if ix.Stats().Keys != 0 {
		t.Fatal("the index must follow the empty directory")
	}
	src.keys = snapshotOf(200)
	step(ReasonKeyCount)

	// a sequence gap sets the incomplete mark; the read clears it
	counts := src.counts
	ix.ApplyBatch(eventOf(9, coord.EventStore, 5))
	step(ReasonGap)
	if src.counts != counts {
		t.Fatal("a gap must not need the key count")
	}
	if ix.AnyIncomplete() {
		t.Fatal("the snapshot must clear the mark")
	}
	step("")

	// the last read is older than the maximum age
	now = now.Add(10 * time.Minute)
	step(ReasonTimer)
	step("")

	if got := p.Resyncs(); got[ReasonNoSnapshot] != 1 || got[ReasonKeyCount] != 3 || got[ReasonGap] != 1 || got[ReasonTimer] != 1 {
		t.Fatalf("resyncs by reason: %v", got)
	}
	if p.Skipped() != 5 {
		t.Fatalf("skipped = %d, want 5", p.Skipped())
	}

	// a check that cannot read the key count is counted and does no read
	src.fail = true
	if _, err := p.CheckAndLoad(ctx); err == nil || p.CheckFailures() != 1 {
		t.Fatal("a failed check must be counted and returned")
	}
}

// Tick in on-demand mode does not read the directory when there is no reason.
func TestPollerOnDemandTick(t *testing.T) {
	src := &fakeSource{keys: snapshotOf(3)}
	p := NewPoller(src, newIndex(t), 5*time.Millisecond, logr.Discard())
	p.SetOnDemand(time.Hour, 0)
	ctx, cancel := context.WithTimeout(t.Context(), 60*time.Millisecond)
	defer cancel()
	p.Run(ctx)
	if p.Loads() != 1 {
		t.Fatalf("loads = %d, want only the first", p.Loads())
	}
	if p.Skipped() < 2 {
		t.Fatalf("skipped = %d, want repeated checks", p.Skipped())
	}
}

// newIndex returns an index on a KV-block index in memory.
func newIndex(t *testing.T) *index.Index {
	t.Helper()
	kv, err := kvblock.NewInMemoryIndex(nil)
	if err != nil {
		t.Fatal(err)
	}
	return index.New(kv, index.TierNames{})
}
