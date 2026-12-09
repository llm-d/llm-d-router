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
	"net/http"
	"net/http/httptest"
	"testing"

	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrlmcache "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/lmcache"
	attrtopology "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/topology"
	"k8s.io/apimachinery/pkg/types"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/lmcacheresidency/hash"
)

const modelPath = "/models/hf/hub/models--Qwen--Qwen3-8B/snapshots/abc"

func tokens(n int) []uint32 {
	t := make([]uint32, n)
	for i := range t {
		t[i] = uint32(i + 7)
	}
	return t
}

// endpoint returns an endpoint on the given node. An empty node gives an
// endpoint with no Topology attribute.
func endpoint(name, node string) fwksched.Endpoint {
	ep := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: types.NamespacedName{Namespace: "ns", Name: name}, Address: "10.0.0." + name}, &fwkdl.Metrics{}, nil)
	if node != "" {
		ep.Put(attrtopology.TopologyAttributeKey, &attrtopology.Topology{Hostname: node})
	}
	return ep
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

func TestProduceMapsPodsToServersAndTiers(t *testing.T) {
	toks := tokens(600)
	srv := fakeCoordinator(t, toks)
	defer srv.Close()
	p, err := New(t.Context(), "res", Config{CoordinatorURL: srv.URL, PollInterval: "0", ModelNames: map[string]string{"Qwen/Qwen3-8B": modelPath}, L2Order: []string{"fs_native"}}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if err := p.poller.LoadOnce(t.Context()); err != nil {
		t.Fatal(err)
	}
	if c := p.configMismatch(); len(c.MissingModels) != 0 || len(c.MissingL2Adapters) != 0 || len(c.SnapshotModels) != 1 {
		t.Fatalf("configured names are in the snapshot: %+v", c)
	}
	wrong, _ := New(t.Context(), "res2", Config{CoordinatorURL: srv.URL, PollInterval: "0", ModelName: "/models/other", L2Order: []string{"fs-native"}}, nil)
	_ = wrong.poller.LoadOnce(t.Context())
	if c := wrong.configMismatch(); len(c.MissingModels) != 1 || len(c.MissingL2Adapters) != 1 {
		t.Fatalf("a wrong model path or adapter name must be reported: %+v", c)
	}
	a1, a2, b1, c := endpoint("a1", "nodeA"), endpoint("a2", "nodeA"), endpoint("b1", "nodeB"), endpoint("c", "192.168.1.9")
	eps := []fwksched.Endpoint{a1, a2, b1, c}
	if err := p.Produce(t.Context(), request(toks), eps); err != nil {
		t.Fatal(err)
	}
	get := func(ep fwksched.Endpoint) *attrlmcache.ResidencyMatchInfo {
		v, ok := ep.Get(p.DataKey())
		if !ok {
			t.Fatalf("no MatchInfo on %s", ep.GetMetadata().Name)
		}
		return v.(*attrlmcache.ResidencyMatchInfo)
	}
	for _, ep := range []fwksched.Endpoint{a1, a2} { // both pods on nodeA read the same server
		m := get(ep)
		if m.Server != "ns:eng:nodeA" || len(m.Tiers) != 2 || m.Tiers[0] != attrlmcache.TierL1 || m.Tiers[1] != attrlmcache.TierL2 || m.Unknown || m.NoData {
			t.Fatalf("%s: %+v", ep.GetMetadata().Name, m)
		}
		if m.TotalChunks != 2 || m.PromptTokens != 600 || m.ChunkSize != 256 || m.TiersByCount[attrlmcache.TierL1] != 1 {
			t.Fatalf("%s counts: %+v", ep.GetMetadata().Name, m)
		}
	}
	if m := get(b1); m.Server != "ns:eng:nodeB" || len(m.Tiers) != 2 || m.Tiers[0] != attrlmcache.TierL2 || m.Tiers[1] != attrlmcache.TierL2 {
		t.Fatalf("b1 reads both chunks from shared L2: %+v", m)
	}
	if m := get(c); m.Server != "" || !m.Unknown {
		t.Fatalf("pod on a node without a server must be unknown: %+v", m)
	}
}

func TestProduceWithoutDataIsNeutral(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { w.WriteHeader(503) }))
	defer srv.Close()
	p, err := New(t.Context(), "res", Config{CoordinatorURL: srv.URL, PollInterval: "0", ModelName: modelPath}, nil)
	if err != nil {
		t.Fatal(err)
	}
	_ = p.poller.LoadOnce(t.Context()) // fails: no data yet
	ep := endpoint("a1", "nodeA")
	if err := p.Produce(t.Context(), request(tokens(600)), []fwksched.Endpoint{ep}); err != nil {
		t.Fatal(err)
	}
	v, _ := ep.Get(p.DataKey())
	if m := v.(*attrlmcache.ResidencyMatchInfo); !m.NoData || len(m.Tiers) != 0 {
		t.Fatalf("expected NoData: %+v", m)
	}
	// short prompt: no complete chunk
	ep2 := endpoint("a1", "nodeA")
	if err := p.Produce(t.Context(), request(tokens(100)), []fwksched.Endpoint{ep2}); err != nil {
		t.Fatal(err)
	}
	v, _ = ep2.Get(p.DataKey())
	if m := v.(*attrlmcache.ResidencyMatchInfo); m.TotalChunks != 0 || m.PromptTokens != 100 {
		t.Fatalf("short prompt: %+v", m)
	}
}

func TestConfigDefaults(t *testing.T) {
	c := Config{CoordinatorURL: "http://c"}
	r, err := c.resolve()
	if err != nil {
		t.Fatal(err)
	}
	if c.ChunkSize != 256 || c.HashAlgorithm != "blake3" || c.Topic != "lmcache-cache-events" || c.WorldSize != 1 || r.poll.Seconds() != 1 || r.stale.Seconds() != 3 {
		t.Fatalf("defaults: cfg=%+v resolved=%+v", c, r)
	}
	k := Config{CoordinatorURL: "http://c", KafkaBootstrapServers: "k1:9092, k2:9092"}
	r, _ = k.resolve()
	if len(r.kafka) != 2 || r.poll.Minutes() != 1 || r.stale.Seconds() != 30 {
		t.Fatalf("kafka defaults: %+v", r)
	}
	if _, err := (&Config{}).resolve(); err == nil {
		t.Fatal("coordinatorURL must be required")
	}
	if _, err := (&Config{CoordinatorURL: "x", HashAlgorithm: "sha256_cbor"}).resolve(); err == nil {
		t.Fatal("only blake3 is implemented")
	}
}

func TestServerLoadFromMPMetricsReachesTheMatch(t *testing.T) {
	toks := tokens(600)
	h := hash.New(256).ChunkHashes(toks)
	// the LMCache server's metrics endpoint: 2 retrieves and 1 store in flight
	mp := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte("lmcache_mp_num_submitted_retrieves_total{device=\"cuda:0\"} 10\nlmcache_mp_num_finished_retrieves_total{device=\"cuda:0\"} 8\n" +
			"lmcache_mp_num_submitted_stores_total{device=\"cuda:0\"} 4\nlmcache_mp_num_finished_stores_total{device=\"cuda:0\"} 3\n"))
	}))
	defer mp.Close()
	host, port := hostPort(t, mp.URL)
	keys := `{"total":1,"keys":[{"key":{"chunk_hash_hex":"` + h[0].Hex() + `","model_name":"` + modelPath + `","kv_rank":16777472,"object_group_id":0,"cache_salt":""},
	  "placements":[{"instance_id":"ns:eng:nodeA","incarnation":1,"tier":"l1","backend":"dram","size_bytes":1,"shared":false}]}]}`
	coord := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/directory/keys":
			_, _ = w.Write([]byte(keys))
		case "/instances":
			// nodeA registered from the metrics server's host; nodeB from an address nobody answers on
			_, _ = w.Write([]byte(`{"instances":[{"instance_id":"ns:eng:nodeA","ip":"` + host + `","metadata":{}},{"instance_id":"ns:eng:nodeB","ip":"192.0.2.1","metadata":{}}]}`))
		default:
			w.WriteHeader(404)
		}
	}))
	defer coord.Close()
	p, err := New(t.Context(), "res", Config{CoordinatorURL: coord.URL, PollInterval: "0", ModelNames: map[string]string{"Qwen/Qwen3-8B": modelPath},
		ServerMetricsPort: port, ServerMetricsInterval: "100ms"}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if err := p.poller.LoadOnce(t.Context()); err != nil {
		t.Fatal(err)
	}
	p.load.ScrapeOnce(t.Context())
	a, b := endpoint("a1", "nodeA"), endpoint("b1", "nodeB")
	if err := p.Produce(t.Context(), request(toks), []fwksched.Endpoint{a, b}); err != nil {
		t.Fatal(err)
	}
	va, _ := a.Get(p.DataKey())
	vb, _ := b.Get(p.DataKey())
	ma, mb := va.(*attrlmcache.ResidencyMatchInfo), vb.(*attrlmcache.ResidencyMatchInfo)
	if ma.ServerRetrieves != 2 || ma.ServerStores != 1 || ma.ServerLoadAt.IsZero() {
		t.Fatalf("nodeA's load must reach its pods: %+v", ma)
	}
	if mb.ServerRetrieves != 0 || !mb.ServerLoadAt.IsZero() {
		t.Fatalf("a server that did not answer has no load: %+v", mb)
	}
	if c := ma.Clone().(*attrlmcache.ResidencyMatchInfo); c.ServerRetrieves != 2 {
		t.Fatal("Clone must keep the load")
	}
	// without serverMetricsPort nothing is polled
	q, _ := New(t.Context(), "res2", Config{CoordinatorURL: coord.URL, PollInterval: "0", ModelName: modelPath}, nil)
	if q.load != nil {
		t.Fatal("server metrics polling must be off by default")
	}
	if _, err := (&Config{CoordinatorURL: "x", ServerMetricsPort: 70000}).resolve(); err == nil {
		t.Fatal("an invalid port must be rejected")
	}
}

func hostPort(t *testing.T, url string) (string, int) {
	t.Helper()
	hp := url[len("http://"):]
	i := len(hp) - 1
	for hp[i] != ':' {
		i--
	}
	port := 0
	for _, c := range hp[i+1:] {
		port = port*10 + int(c-'0')
	}
	return hp[:i], port
}
