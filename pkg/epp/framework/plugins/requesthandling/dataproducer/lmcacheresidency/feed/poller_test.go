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
}

func (f *fakeSource) Keys(context.Context) (*coord.KeysSnapshot, error) {
	f.calls++
	if f.fail {
		return nil, errors.New("down")
	}
	return f.keys, nil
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
	if s := ix.Server("ns:e:n1"); s == nil || s.IP != "10.0.0.9" || s.Node != "n1" {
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

// newIndex returns an index on a KV-block index in memory.
func newIndex(t *testing.T) *index.Index {
	t.Helper()
	kv, err := kvblock.NewInMemoryIndex(nil)
	if err != nil {
		t.Fatal(err)
	}
	return index.New(kv, index.TierNames{})
}
