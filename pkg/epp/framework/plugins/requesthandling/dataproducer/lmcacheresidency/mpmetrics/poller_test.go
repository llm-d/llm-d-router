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

package mpmetrics

import (
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/go-logr/logr"
)

// an LMCache server exposition as lmcache/vllm-openai:v0.5.6 writes it: one
// series per device, _created companions, unrelated families around.
const exposition = `# HELP lmcache_mp_num_submitted_retrieves_total Total retrieves
# TYPE lmcache_mp_num_submitted_retrieves_total counter
lmcache_mp_num_submitted_retrieves_total{device="cuda:0"} 2931.0
lmcache_mp_num_submitted_retrieves_total{device="cuda:1"} 2884.0
lmcache_mp_num_submitted_retrieves_created{device="cuda:0"} 1.793e+09
lmcache_mp_num_finished_retrieves_total{device="cuda:0"} 2929.0
lmcache_mp_num_finished_retrieves_total{device="cuda:1"} 2883.0
lmcache_mp_num_submitted_stores_total{device="cuda:0"} 50.0
lmcache_mp_num_finished_stores_total{device="cuda:0"} 50.0
lmcache_mp_active_prefetch_jobs 0.0
grpc_server_call_started_total{grpc_method="lmcache.mp.LMCacheDrivenService/Retrieve"} 11434.0
`

func TestParseSumsDevicesAndSubtracts(t *testing.T) {
	l, err := Parse(strings.NewReader(exposition))
	if err != nil {
		t.Fatal(err)
	}
	if l.Retrieves != 3 || l.Stores != 0 {
		t.Fatalf("retrieves %d stores %d, want 3 and 0", l.Retrieves, l.Stores)
	}
	if _, err := Parse(strings.NewReader("python_info{v=\"3\"} 1\n")); err != ErrNoCounters {
		t.Fatalf("an exposition without the counters must be an error, got %v", err)
	}
	// finished ahead of submitted (a restart between the two families) is 0
	l, _ = Parse(strings.NewReader("lmcache_mp_num_submitted_retrieves_total{device=\"cuda:0\"} 1\nlmcache_mp_num_finished_retrieves_total{device=\"cuda:0\"} 3\n"))
	if l.Retrieves != 0 {
		t.Fatalf("retrieves %d, want 0", l.Retrieves)
	}
}

func TestScrapeKeepsOnlyServersThatAnswer(t *testing.T) {
	good := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/metrics" {
			w.WriteHeader(404)
			return
		}
		_, _ = w.Write([]byte(exposition))
	}))
	defer good.Close()
	bad := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { w.WriteHeader(500) }))
	defer bad.Close()
	host, port := splitHostPort(t, good.URL)
	_, badPort := splitHostPort(t, bad.URL)
	if port != badPort {
		// the poller uses one port for every server; point both at the good
		// port and make the bad one unreachable instead
		bad.Close()
	}
	targets := []Target{{ID: "srv-a", IP: host}, {ID: "srv-b", IP: "192.0.2.1"}} // 192.0.2.1 is TEST-NET, unreachable
	p := New(port, 100*time.Millisecond, func() []Target { return targets }, logr.Discard())
	ctx, cancel := context.WithTimeout(t.Context(), 2*time.Second)
	defer cancel()
	p.ScrapeOnce(ctx)
	if l, ok := p.Load("srv-a"); !ok || l.Retrieves != 3 || l.At.IsZero() {
		t.Fatalf("srv-a: %+v %v", l, ok)
	}
	if _, ok := p.Load("srv-b"); ok {
		t.Fatal("a server that did not answer must have no load value")
	}
	if s, f := p.Counters(); s != 2 || f != 1 {
		t.Fatalf("scrapes %d failures %d, want 2 and 1", s, f)
	}
	// a server that stops answering loses its value
	targets = []Target{{ID: "srv-a", IP: "192.0.2.1"}}
	p.ScrapeOnce(ctx)
	if _, ok := p.Load("srv-a"); ok {
		t.Fatal("a stale value must not survive a failed scrape")
	}
}

func splitHostPort(t *testing.T, url string) (string, int) {
	t.Helper()
	hp := strings.TrimPrefix(url, "http://")
	i := strings.LastIndexByte(hp, ':')
	var port int
	for _, c := range hp[i+1:] {
		port = port*10 + int(c-'0')
	}
	return hp[:i], port
}
