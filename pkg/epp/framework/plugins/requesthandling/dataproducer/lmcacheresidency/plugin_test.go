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
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"slices"
	"sort"
	"strings"
	"testing"
	"time"

	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/sets"

	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrtopology "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/topology"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/lmcacheresidency/coord"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/lmcacheresidency/hash"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/preciseprefixcache"
	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
)

const modelPath = "/models/hf/hub/models--Qwen--Qwen3-8B/snapshots/abc"

func tokens(n int) []uint32 {
	t := make([]uint32, n)
	for i := range t {
		t[i] = uint32(i + 7)
	}
	return t
}

// topoKey is the key of the Topology attribute that the fake host consumes.
var topoKey = attrtopology.TopologyAttributeKey.WithNonEmptyProducerName("topo")

// endpoint returns an endpoint on the given node. An empty node gives an
// endpoint with no Topology attribute.
func endpoint(name, node string) fwksched.Endpoint {
	return endpointAt(name, node, "")
}

// endpointAt is endpoint with the IP of the node in the metadata.
func endpointAt(name, node, nodeAddress string) fwksched.Endpoint {
	ep := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: types.NamespacedName{Namespace: "ns", Name: name}, Address: "10.0.0." + name, NodeAddress: nodeAddress}, &fwkdl.Metrics{}, nil)
	if node != "" {
		ep.Put(topoKey, &attrtopology.Topology{Hostname: node})
	}
	return ep
}

// fakeHost is the part of precise-prefix-cache-producer that the plugin uses.
type fakeHost struct {
	kv      kvblock.Index
	sources []preciseprefixcache.TierSource
}

func (h *fakeHost) AddTierSource(s preciseprefixcache.TierSource) { h.sources = append(h.sources, s) }
func (h *fakeHost) KVBlockIndex() kvblock.Index                   { return h.kv }
func (h *fakeHost) TopologyDataKey() plugin.DataKey               { return topoKey }

func newFakeHost(t *testing.T) *fakeHost {
	t.Helper()
	kv, err := kvblock.NewInMemoryIndex(nil)
	if err != nil {
		t.Fatal(err)
	}
	return &fakeHost{kv: kv}
}

// testConfig is a configuration for the coordinator at url.
func testConfig(url string) Config {
	return Config{SharedIndexProducerRef: "prefix", CoordinatorURL: url, PollInterval: "0", ModelNames: map[string]string{"Qwen/Qwen3-8B": modelPath}, L2Order: []string{"fs_native"}}
}

func request(toks []uint32) *fwksched.InferenceRequest {
	return &fwksched.InferenceRequest{RequestID: "r1", TargetModel: "Qwen/Qwen3-8B",
		Body: &fwkrequest.InferenceRequestBody{TokenizedRequest: fwkrequest.NewTokenizedRequest([][]uint32{toks})}}
}

// coordinator with two servers; chunk hashes of the 600-token prompt:
// chunk 0 in L1 of nodeA and shared L2, chunk 1 shared L2 only.
func fakeCoordinator(t *testing.T, toks []uint32) *httptest.Server {
	h := hash.New(256).ChunkHashes(toks)
	if len(h) != 2 {
		t.Fatalf("test prompt must have 2 chunks, got %d", len(h))
	}
	keys := `{"total":2,"keys":[
	 {"key":{"chunk_hash_hex":"` + h[0].Hex() + `","model_name":"` + modelPath + `","kv_rank":16777472,"object_group_id":0,"cache_salt":""},
	  "placements":[{"instance_id":"ns:eng:nodeA","incarnation":1,"tier":"l1","backend":"dram","size_bytes":1,"shared":false},
	                {"instance_id":"ns:eng:nodeA","incarnation":1,"tier":"l2","backend":"fs_native","size_bytes":1,"shared":true}]},
	 {"key":{"chunk_hash_hex":"` + h[1].Hex() + `","model_name":"` + modelPath + `","kv_rank":16777472,"object_group_id":0,"cache_salt":""},
	  "placements":[{"instance_id":"ns:eng:nodeB","incarnation":1,"tier":"l2","backend":"fs_native","size_bytes":1,"shared":true}]}]}`
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/directory/keys":
			_, _ = w.Write([]byte(keys))
		case "/instances":
			_, _ = w.Write([]byte(`{"instances":[{"instance_id":"ns:eng:nodeA","ip":"10.1.0.1","metadata":{}},{"instance_id":"ns:eng:nodeB","ip":"10.1.0.2","metadata":{}}]}`))
		default:
			w.WriteHeader(404)
		}
	}))
}

// ranges gives the token ranges of a location as text, for example "0-256".
func ranges(res *preciseprefixcache.TierPlacements, location string) string {
	var out []string
	for _, pl := range res.Placements {
		if pl.LocationID == location {
			out = append(out, fmt.Sprintf("%d-%d", pl.StartToken, pl.EndToken))
		}
	}
	sort.Strings(out)
	return strings.Join(out, " ")
}

const (
	l1OfA = "lmcache/ns:eng:nodeA/l1"
	pool  = "lmcache/shared/fs_native"
)

// The coordinator of fakeCoordinator: chunk 0 is in L1 of nodeA and in the
// shared L2, chunk 1 is in the shared L2 only.
func TestTierPlacements(t *testing.T) {
	toks := tokens(600)
	srv := fakeCoordinator(t, toks)
	defer srv.Close()
	host := newFakeHost(t)
	p, err := New(t.Context(), "res", testConfig(srv.URL), nil, host)
	if err != nil {
		t.Fatal(err)
	}
	if len(host.sources) != 1 {
		t.Fatalf("the plugin did not register as a tier source: %d sources", len(host.sources))
	}
	// a1 and a2 are on nodeA and b1 is on nodeB, from the Topology attribute.
	// c is on a node with no LMCache server. d has no Topology attribute and
	// the node address of nodeB.
	a1, a2, b1, c := endpoint("a1", "nodeA"), endpoint("a2", "nodeA"), endpoint("b1", "nodeB"), endpoint("c", "192.168.1.9")
	d := endpointAt("d", "", "10.1.0.2")
	eps := []fwksched.Endpoint{a1, a2, b1, c, d}

	// before the first snapshot: no data
	if got := p.TierPlacements(t.Context(), request(toks), eps); got != nil {
		t.Fatalf("before the first snapshot: %v", got)
	}
	if err := p.LoadOnce(t.Context()); err != nil {
		t.Fatal(err)
	}

	got := p.TierPlacements(t.Context(), request(toks), eps)
	if ranges(got, l1OfA) != "0-256" || ranges(got, pool) != "0-512" || len(got.Placements) != 2 {
		t.Errorf("placements = %+v, want tokens 0-256 in L1 of nodeA and 0-512 in the shared L2", got.Placements)
	}
	for _, pl := range got.Placements {
		switch pl.LocationID {
		case l1OfA:
			if pl.Tier != "node_cpu" || pl.Generation != "1" {
				t.Errorf("L1 placement = %+v, want tier node_cpu and generation 1", pl)
			}
		case pool:
			if pl.Tier != "shared_storage" || pl.Generation != "" {
				t.Errorf("shared placement = %+v, want tier shared_storage and no generation", pl)
			}
		}
	}
	for _, ep := range []fwksched.Endpoint{a1, a2} { // both pods on nodeA read the same server
		if o := got.Readers[ep.GetMetadata().ID]; !slices.Equal(o, []string{l1OfA, pool}) {
			t.Errorf("%s reads %v, want L1 of nodeA and then the shared L2", ep.GetMetadata().ID.Name, o)
		}
	}
	for _, ep := range []fwksched.Endpoint{b1, d} {
		if o := got.Readers[ep.GetMetadata().ID]; !slices.Equal(o, []string{pool}) {
			t.Errorf("%s reads %v, want only the shared L2", ep.GetMetadata().ID.Name, o)
		}
	}
	if _, ok := got.Readers[c.GetMetadata().ID]; ok {
		t.Errorf("an endpoint on a node with no server is a reader: %v", got.Readers[c.GetMetadata().ID])
	}

	// a short prompt has no complete chunk
	if got := p.TierPlacements(t.Context(), request(tokens(100)), eps); got != nil {
		t.Errorf("short prompt: %v", got)
	}
}

// A chunk is in the result when the chunk before it is in no location.
func TestTierPlacementsAreSparse(t *testing.T) {
	toks := tokens(600)
	srv := fakeCoordinator(t, toks)
	defer srv.Close()
	host := newFakeHost(t)
	cfg := testConfig(srv.URL)
	cfg.L2Order = []string{"other"} // the shared L2 of the coordinator does not count
	p, err := New(t.Context(), "res", cfg, nil, host)
	if err != nil {
		t.Fatal(err)
	}
	if err := p.LoadOnce(t.Context()); err != nil {
		t.Fatal(err)
	}
	// The first chunk leaves the L1 of nodeA: a chunk of a longer prompt
	// with the same first chunk is then in no location.
	long := append(tokens(600)[:256:256], tokens(900)[300:900]...)
	h := hash.New(256).ChunkHashes(long)
	if len(h) != 3 {
		t.Fatalf("test prompt must have 3 chunks, got %d", len(h))
	}
	p.ix.ApplySnapshot([]coord.KeyPlacements{{
		Key:        coord.ObjectKey{ChunkHashHex: h[1].Hex(), ModelName: modelPath, KVRank: 16777472},
		Placements: []coord.Placement{{InstanceID: "ns:eng:nodeA", Incarnation: 4, Tier: coord.TierL1}},
	}})
	got := p.TierPlacements(t.Context(), request(long), []fwksched.Endpoint{endpoint("a1", "nodeA")})
	if got == nil || ranges(got, l1OfA) != "256-512" || len(got.Placements) != 1 {
		t.Fatalf("placements = %+v, want only tokens 256-512 in L1 of nodeA", got)
	}
	if got.Placements[0].Generation != "4" {
		t.Errorf("generation = %q, want the incarnation 4", got.Placements[0].Generation)
	}
}

// The placements are entries of the index of the host.
func TestPlacementsAreInTheIndexOfTheHost(t *testing.T) {
	toks := tokens(600)
	srv := fakeCoordinator(t, toks)
	defer srv.Close()
	host := newFakeHost(t)
	p, err := New(t.Context(), "res", testConfig(srv.URL), nil, host)
	if err != nil {
		t.Fatal(err)
	}
	if err := p.LoadOnce(t.Context()); err != nil {
		t.Fatal(err)
	}
	if st := p.ix.Stats(); st.Keys != 2 || st.Servers != 2 {
		t.Fatalf("index = %+v, want 2 keys and 2 servers", st)
	}
	if err := host.kv.Clear(t.Context(), kvblock.ScopedIdentifier(kvblock.ScopeNode, "ns:eng:nodeA", "")); err != nil {
		t.Fatal(err)
	}
	got := p.TierPlacements(t.Context(), request(toks), []fwksched.Endpoint{endpoint("a1", "nodeA")})
	if ranges(got, l1OfA) != "" || ranges(got, pool) != "0-512" {
		t.Errorf("after a clear of the L1 entries in the index of the host: %+v, want only tokens 0-512 in the shared L2", got.Placements)
	}
}

func TestConfigCheck(t *testing.T) {
	srv := fakeCoordinator(t, tokens(600))
	defer srv.Close()
	p, err := New(t.Context(), "res", testConfig(srv.URL), nil, newFakeHost(t))
	if err != nil {
		t.Fatal(err)
	}
	if err := p.LoadOnce(t.Context()); err != nil {
		t.Fatal(err)
	}
	if c := p.configMismatch(); len(c.MissingModels) != 0 || len(c.MissingL2Adapters) != 0 || len(c.SnapshotModels) != 1 {
		t.Fatalf("configured names are in the snapshot: %+v", c)
	}
	cfg := testConfig(srv.URL)
	cfg.ModelNames, cfg.ModelName, cfg.L2Order = nil, "/models/other", []string{"fs-native"}
	wrong, err := New(t.Context(), "res2", cfg, nil, newFakeHost(t))
	if err != nil {
		t.Fatal(err)
	}
	if err := wrong.LoadOnce(t.Context()); err != nil {
		t.Fatal(err)
	}
	if c := wrong.configMismatch(); len(c.MissingModels) != 1 || len(c.MissingL2Adapters) != 1 {
		t.Fatalf("a wrong model path or adapter name must be reported: %+v", c)
	}
}

func TestConfigDefaults(t *testing.T) {
	c := Config{SharedIndexProducerRef: "prefix", CoordinatorURL: "http://c"}
	r, err := c.resolve()
	if err != nil {
		t.Fatal(err)
	}
	if c.ChunkSize != 256 || c.HashAlgorithm != "blake3" || c.WorldSize != 1 || r.poll.Seconds() != 1 || r.stale.Seconds() != 3 {
		t.Fatalf("defaults: cfg=%+v resolved=%+v", c, r)
	}
	once := Config{SharedIndexProducerRef: "prefix", CoordinatorURL: "http://c", PollInterval: "0"}
	r, _ = once.resolve()
	if r.poll != 0 || r.stale != 0 {
		t.Fatalf("no polling: %+v, want no stale limit", r)
	}
	if _, err := (&Config{SharedIndexProducerRef: "prefix"}).resolve(); err == nil {
		t.Fatal("coordinatorURL must be required")
	}
	if _, err := (&Config{CoordinatorURL: "http://c"}).resolve(); err == nil {
		t.Fatal("sharedIndexProducerRef must be required")
	}
	if _, err := (&Config{SharedIndexProducerRef: "prefix", CoordinatorURL: "x", HashAlgorithm: "sha256_cbor"}).resolve(); err == nil {
		t.Fatal("only blake3 is implemented")
	}
	if _, err := New(t.Context(), "res", c, nil, nil); err == nil {
		t.Fatal("a host must be required")
	}
}

func TestConfigParserRejectsAnUnknownField(t *testing.T) {
	ok := `{"sharedIndexProducerRef":"prefix","coordinatorURL":"http://c"}`
	parsed, err := ConfigParser(json.NewDecoder(strings.NewReader(ok)), nil)
	if err != nil {
		t.Fatal(err)
	}
	if cfg := parsed.(*Config); cfg.SharedIndexProducerRef != "prefix" {
		t.Fatalf("config = %+v", cfg)
	}
	// serverMetricsPort was a parameter of the first design
	old := `{"sharedIndexProducerRef":"prefix","coordinatorURL":"http://c","serverMetricsPort":8080}`
	if _, err := ConfigParser(json.NewDecoder(strings.NewReader(old)), nil); err == nil {
		t.Fatal("a field that is not a parameter must be rejected")
	}
}

// hangingKV is a KV-block index whose Lookup waits for the end of its context.
type hangingKV struct {
	kvblock.Index
	hang bool
}

func (h *hangingKV) Lookup(ctx context.Context, keys []kvblock.BlockHash, pods sets.Set[string]) (map[kvblock.BlockHash][]kvblock.PodEntry, error) {
	if h.hang {
		<-ctx.Done()
		return nil, ctx.Err()
	}
	return h.Index.Lookup(ctx, keys, pods)
}

// A lookup that does not end within lookupTimeout gives no tier data. A tier
// with the value 0 would replace the value that the host has for the tier.
func TestTierPlacementsGivesNoDataAfterTheTimeLimit(t *testing.T) {
	toks := tokens(600)
	srv := fakeCoordinator(t, toks)
	defer srv.Close()
	host := newFakeHost(t)
	kv := &hangingKV{Index: host.kv}
	host.kv = kv
	cfg := testConfig(srv.URL)
	cfg.LookupTimeout = "20ms"
	p, err := New(t.Context(), "res", cfg, nil, host)
	if err != nil {
		t.Fatal(err)
	}
	if err := p.LoadOnce(t.Context()); err != nil {
		t.Fatal(err)
	}
	eps := []fwksched.Endpoint{endpoint("a1", "nodeA")}
	if got := p.TierPlacements(t.Context(), request(toks), eps); got == nil || len(got.Readers) != 1 {
		t.Fatalf("before the index hangs: %v, want data for 1 endpoint", got)
	}
	kv.hang = true
	start := time.Now()
	if got := p.TierPlacements(t.Context(), request(toks), eps); got != nil {
		t.Fatalf("with an index that hangs: %v, want no data", got)
	}
	if d := time.Since(start); d > time.Second {
		t.Fatalf("the lookup took %s, want about lookupTimeout (20ms)", d)
	}
	if _, err := (&Config{SharedIndexProducerRef: "prefix", CoordinatorURL: "http://c", LookupTimeout: "0"}).resolve(); err == nil {
		t.Fatal("a lookupTimeout of 0 must be rejected")
	}
}
