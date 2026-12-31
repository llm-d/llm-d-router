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

package datalayer

import (
	"context"
	"encoding/json"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"slices"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/cross_plugin/p2p"
	extractormetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/extractor/metrics"
	sourcemetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/metrics"
)

type fixedPeers []fwkdl.PeerMetadata

func (p fixedPeers) Peers() []fwkdl.PeerMetadata { return p }

func (fixedPeers) SelfID() fwkdl.ID { return fwkdl.ID{} }

func (fixedPeers) Ready() <-chan struct{} { return nil }

// identifiedPeers is the peer set of a replica that knows its own ID.
type identifiedPeers struct {
	fixedPeers
	self fwkdl.ID
}

func (p identifiedPeers) SelfID() fwkdl.ID { return p.self }

// localReplicas returns n replicas with a free port each.
func localReplicas(t testing.TB, n int) []fwkdl.PeerMetadata {
	t.Helper()
	replicas := make([]fwkdl.PeerMetadata, n)
	listeners := make([]net.Listener, n)
	for i := range n {
		var err error
		listeners[i], err = net.Listen("tcp", "127.0.0.1:0")
		require.NoError(t, err)
		port := strconv.Itoa(listeners[i].Addr().(*net.TCPAddr).Port)
		replicas[i] = fwkdl.PeerMetadata{ID: fwkdl.ID{Namespace: "router", Name: "epp-" + port}, Address: "127.0.0.1", Port: port}
	}
	for _, listener := range listeners {
		require.NoError(t, listener.Close())
	}
	return replicas
}

// startScrapingReplica starts a data layer that polls every 50 ms and exchanges
// state over the p2p syncer. It runs until ctx ends.
func startScrapingReplica(ctx context.Context, t testing.TB, peers fwkdl.PeerSource, syncInterval time.Duration, share bool, syncerParams string) *Runtime {
	t.Helper()
	handle := fwkplugin.NewEppHandle(ctx, nil)
	create := func(factory fwkplugin.FactoryFunc, params string) fwkplugin.Plugin {
		plugin, err := factory("test", json.NewDecoder(strings.NewReader(params)), handle)
		require.NoError(t, err)
		return plugin
	}
	syncer := create(p2p.P2PSyncerFactory, syncerParams).(*p2p.P2PSyncer)
	syncer.SetPeerSource(peers)
	extractor := create(extractormetrics.CoreMetricsExtractorFactory, fmt.Sprintf(`{"syncCrossReplicaState": %t}`, share))

	r := NewRuntime(50 * time.Millisecond)
	require.NoError(t, extractor.(fwkdl.Registrant).RegisterDependencies(r))
	require.NoError(t, r.Configure(&Config{
		Sources:      []DataSourceConfig{{Plugin: create(sourcemetrics.MetricsDataSourceFactory, `{}`), Extractors: []fwkplugin.Plugin{extractor}}},
		Syncer:       syncer,
		SyncInterval: syncInterval,
	}, logr.Discard()))
	if share {
		extractor.(fwkdl.ScrapeSharer).SetPeerSource(peers)
	}
	require.NoError(t, r.StartCrossReplicaSync(ctx))
	return r
}

// TestReplicaReadsEndpointScrapedByItsPeers runs three data layers over the p2p
// syncer. The first scrapes the endpoint until it crashes, then the second does.
// The third never reaches the engine.
func TestReplicaReadsEndpointScrapedByItsPeers(t *testing.T) {
	for _, protocol := range []string{"v1", "v2"} {
		t.Run(protocol, func(t *testing.T) {
			const replicas = 3
			peers := localReplicas(t, replicas)

			var owner, scrapes atomic.Int64
			endpoints := make([]fwkdl.Endpoint, replicas)
			crash := make([]context.CancelFunc, replicas)
			for i := range replicas {
				engine := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					if owner.Load() != int64(i) {
						http.NotFound(w, r)
						return
					}
					fmt.Fprintf(w, "vllm:num_requests_waiting %d\nvllm:num_requests_running 2\nvllm:kv_cache_usage_perc 0.5\n", scrapes.Add(1))
				}))
				t.Cleanup(engine.Close)
				var ctx context.Context
				ctx, crash[i] = context.WithCancel(t.Context())
				r := startScrapingReplica(ctx, t, fixedPeers(slices.Delete(slices.Clone(peers), i, i+1)), 20*time.Millisecond, true,
					fmt.Sprintf(`{"port": %q, "protocolVersion": %q, "stateTTL": "1m"}`, peers[i].Port, protocol))
				endpoints[i] = r.NewEndpoint(ctx, &fwkdl.EndpointMetadata{ID: fwkdl.ID{Namespace: "ns", Name: "pod"}, MetricsHost: engine.Listener.Addr().String()})
				require.NotNil(t, endpoints[i])
				t.Cleanup(func() { r.ReleaseEndpoint(endpoints[i]) })
			}
			assert.NotContains(t, endpoints[2].GetAttributes().Keys(), fwkplugin.DataKey{}, "the extractor writes its imports itself")

			follows := func() {
				t.Helper()
				from := int(scrapes.Load())
				require.EventuallyWithT(t, func(c *assert.CollectT) {
					metrics := endpoints[2].GetMetrics()
					assert.Greater(c, metrics.WaitingQueueSize, from+3)
					assert.InDelta(c, 0.5, metrics.KVCacheUsagePercent, 0)
					assert.Less(c, time.Since(metrics.UpdateTime), 500*time.Millisecond)
				}, 10*time.Second, 10*time.Millisecond)
			}
			follows()
			crash[0]()
			owner.Store(1)
			follows()
		})
	}
}

// scrapeFleet is a set of EPP replicas in one process that poll the same engines.
type scrapeFleet struct {
	endpoints [][]fwkdl.Endpoint // by replica and engine
	crash     []context.CancelFunc
	engines   []*httptest.Server
	scrapes   []atomic.Int64 // by engine
}

func newScrapeFleet(t testing.TB, replicas, engines int, syncInterval time.Duration, share bool) *scrapeFleet {
	t.Helper()
	f := &scrapeFleet{
		endpoints: make([][]fwkdl.Endpoint, replicas),
		crash:     make([]context.CancelFunc, replicas),
		scrapes:   make([]atomic.Int64, engines),
	}
	hosts := make([]string, engines)
	for i := range engines {
		engine := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			f.scrapes[i].Add(1)
			fmt.Fprint(w, "vllm:num_requests_waiting 1\nvllm:num_requests_running 2\nvllm:kv_cache_usage_perc 0.5\n")
		}))
		t.Cleanup(engine.Close)
		f.engines = append(f.engines, engine)
		hosts[i] = engine.Listener.Addr().String()
	}
	peers := localReplicas(t, replicas)
	for i, self := range peers {
		ctx, cancel := context.WithCancel(logr.NewContext(context.WithoutCancel(t.Context()), logr.Discard()))
		t.Cleanup(cancel)
		f.crash[i] = cancel
		source := identifiedPeers{fixedPeers: slices.Delete(slices.Clone(peers), i, i+1), self: self.ID}
		r := startScrapingReplica(ctx, t, source, syncInterval, share, fmt.Sprintf(`{"port": %q}`, self.Port))
		for engine, host := range hosts {
			ep := r.NewEndpoint(ctx, &fwkdl.EndpointMetadata{ID: fwkdl.ID{Namespace: "ns", Name: "pod-" + strconv.Itoa(engine)}, MetricsHost: host})
			require.NotNil(t, ep)
			f.endpoints[i] = append(f.endpoints[i], ep)
		}
	}
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		assert.Less(c, f.oldest(0), time.Second)
	}, 20*time.Second, 10*time.Millisecond, "every replica gets the metrics of every engine")
	return f
}

// oldest returns the age of the oldest metrics at the replicas from first on.
func (f *scrapeFleet) oldest(first int) time.Duration {
	var oldest time.Duration
	for _, endpoints := range f.endpoints[first:] {
		for _, ep := range endpoints {
			oldest = max(oldest, time.Since(ep.GetMetrics().UpdateTime))
		}
	}
	return oldest
}

// rate returns the scrapes per second of all engines together during d.
func (f *scrapeFleet) rate(d time.Duration) float64 {
	count := func() (n int64) {
		for i := range f.scrapes {
			n += f.scrapes[i].Load()
		}
		return n
	}
	before, start := count(), time.Now()
	time.Sleep(d)
	return float64(count()-before) / time.Since(start).Seconds()
}

// TestReplicasSplitScrapes runs four replicas against twelve engines, each of
// which one replica polls 20 times a second.
func TestReplicasSplitScrapes(t *testing.T) {
	const engines = 12
	f := newScrapeFleet(t, 4, engines, 20*time.Millisecond, true)
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		assert.Less(c, f.rate(500*time.Millisecond), 1.5*20*engines)
		assert.Less(c, f.oldest(0), 500*time.Millisecond)
	}, 20*time.Second, 10*time.Millisecond)

	f.crash[0]() // its peers keep it in their list
	crashed := time.Now()
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		assert.Less(c, f.oldest(1), min(500*time.Millisecond, time.Since(crashed)), "another replica polls what the first one did")
		assert.Less(c, f.rate(500*time.Millisecond), 1.5*20*engines)
	}, 20*time.Second, 10*time.Millisecond)
}

// BenchmarkShardedScraping reports, for 4 replicas and 100 engines, the scrapes per
// second and the age that metrics reach at the other replicas when one crashes.
func BenchmarkShardedScraping(b *testing.B) {
	const replicas, engines = 4, 100
	for _, bc := range []struct {
		name         string
		share        bool
		syncInterval time.Duration
	}{
		{name: "off", syncInterval: 200 * time.Millisecond},
		{name: "sync=200ms", share: true, syncInterval: 200 * time.Millisecond},
		{name: "sync=20ms", share: true, syncInterval: 20 * time.Millisecond},
	} {
		b.Run(bc.name, func(b *testing.B) {
			var rate, age, takeover float64
			for range b.N {
				f := newScrapeFleet(b, replicas, engines, bc.syncInterval, bc.share)
				time.Sleep(2 * time.Second) // the links between the replicas are up
				rate += f.rate(5 * time.Second)
				worst := func(d time.Duration, first int) (oldest time.Duration) {
					for end := time.Now().Add(d); time.Now().Before(end); time.Sleep(5 * time.Millisecond) {
						oldest = max(oldest, f.oldest(first))
					}
					return oldest
				}
				age += float64(worst(5*time.Second, 1).Milliseconds())
				f.crash[0]()
				takeover += float64(worst(3*time.Second, 1).Milliseconds())
				for _, crash := range f.crash {
					crash()
				}
				for _, engine := range f.engines {
					engine.Close()
				}
			}
			n := float64(b.N)
			b.ReportMetric(rate/n, "scrapes/s")
			b.ReportMetric(rate/n/engines, "scrapes/s/engine")
			b.ReportMetric(age/n, "ms-oldest")
			b.ReportMetric(takeover/n, "ms-oldest-after-crash")
			b.ReportMetric(0, "ns/op")
		})
	}
}
