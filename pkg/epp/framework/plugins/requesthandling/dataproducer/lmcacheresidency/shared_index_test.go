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

package lmcacheresidency

import (
	"testing"

	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/preciseprefixcache"
	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
)

type fakeHost struct {
	kv      kvblock.Index
	sources []preciseprefixcache.TierSource
}

func (h *fakeHost) AddTierSource(s preciseprefixcache.TierSource) { h.sources = append(h.sources, s) }
func (h *fakeHost) KVBlockIndex() kvblock.Index                   { return h.kv }

func newFakeHost(t *testing.T) *fakeHost {
	t.Helper()
	kv, err := kvblock.NewInMemoryIndex(nil)
	if err != nil {
		t.Fatal(err)
	}
	return &fakeHost{kv: kv}
}

// The coordinator of fakeCoordinator: chunk 0 is in L1 of nodeA and in the
// shared L2, chunk 1 is in the shared L2 only.
func TestTierPrefixTokensSharedIndex(t *testing.T) {
	toks := tokens(600)
	srv := fakeCoordinator(t, toks)
	defer srv.Close()
	host := newFakeHost(t)
	p, err := NewWithHost(t.Context(), "res", Config{CoordinatorURL: srv.URL, PollInterval: "0", ModelNames: map[string]string{"Qwen/Qwen3-8B": modelPath}, L2Order: []string{"fs_native"}}, nil, host)
	if err != nil {
		t.Fatal(err)
	}
	if len(host.sources) != 1 {
		t.Fatalf("the producer did not register as a tier source: %d sources", len(host.sources))
	}
	a1, a2, b1, c := endpoint("a1", "nodeA"), endpoint("a2", "nodeA"), endpoint("b1", "nodeB"), endpoint("c", "192.168.1.9")
	eps := []fwksched.Endpoint{a1, a2, b1, c}

	// before the first snapshot: no data
	if got := p.TierPrefixTokens(t.Context(), request(toks), eps); got != nil {
		t.Fatalf("before the first snapshot: %v", got)
	}
	if err := p.poller.LoadOnce(t.Context()); err != nil {
		t.Fatal(err)
	}

	// before Produce recorded the servers, no endpoint has a server
	if got := p.TierPrefixTokens(t.Context(), request(toks), eps); len(got) != 0 {
		t.Fatalf("before Produce: %v", got)
	}
	if err := p.Produce(t.Context(), request(toks), eps); err != nil {
		t.Fatal(err)
	}
	got := p.TierPrefixTokens(t.Context(), request(toks), eps)
	for _, ep := range []fwksched.Endpoint{a1, a2} {
		tiers := got[ep.GetMetadata().ID]
		if tiers["cpu"] != 256 || tiers["shared_storage"] != 512 || tiers["storage"] != 0 {
			t.Errorf("%s: %v, want cpu 256, shared_storage 512", ep.GetMetadata().ID.Name, tiers)
		}
	}
	if tiers := got[b1.GetMetadata().ID]; tiers["cpu"] != 0 || tiers["shared_storage"] != 512 {
		t.Errorf("b1: %v, want cpu 0, shared_storage 512", tiers)
	}
	if _, ok := got[c.GetMetadata().ID]; ok {
		t.Errorf("an endpoint on a node with no server has an entry: %v", got[c.GetMetadata().ID])
	}

	// Produce publishes nothing in this mode
	if err := p.Produce(t.Context(), request(toks), eps); err != nil {
		t.Fatal(err)
	}
	if _, ok := a1.Get(p.DataKey()); ok {
		t.Error("Produce published a ResidencyMatchInfo in shared-index mode")
	}
	if len(p.Produces()) != 0 {
		t.Errorf("Produces = %v, want nothing", p.Produces())
	}

	// a short prompt has no complete chunk
	if got := p.TierPrefixTokens(t.Context(), request(tokens(100)), eps); got != nil {
		t.Errorf("short prompt: %v", got)
	}
}
