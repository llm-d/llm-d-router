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
package metrics

import (
	"cmp"
	"fmt"
	"slices"
	"testing"
	"testing/synctest"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	sourcemetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/metrics"
)

const (
	testPollInterval = 50 * time.Millisecond
	testSyncInterval = 200 * time.Millisecond
	testFallback     = testPollInterval + 2*testSyncInterval
)

type peerList struct {
	self  string
	peers []string
	reads int
}

func (p *peerList) SelfID() types.NamespacedName {
	if p.self == "" {
		return types.NamespacedName{}
	}
	return types.NamespacedName{Namespace: "router", Name: p.self}
}

func (p *peerList) Ready() <-chan struct{} { return nil }

func (p *peerList) Peers() []fwkdl.PeerMetadata {
	p.reads++
	peers := make([]fwkdl.PeerMetadata, 0, len(p.peers))
	for _, name := range p.peers {
		if name != p.self {
			peers = append(peers, fwkdl.PeerMetadata{ID: types.NamespacedName{Namespace: "router", Name: name}})
		}
	}
	return peers
}

type shardingReplica struct {
	exchangingReplica
	name    string
	list    *peerList
	page    sourcemetrics.PrometheusMetricMap // what the engine answers this replica
	scrapes int
	oldest  time.Duration // age the metrics of the endpoint reached
}

// scrapingReplicas is a set of replicas that share one endpoint.
type scrapingReplicas []*shardingReplica

func newScrapingReplicas(t testing.TB, names ...string) scrapingReplicas {
	replicas := make(scrapingReplicas, len(names))
	for i, name := range names {
		r := &shardingReplica{
			exchangingReplica: newExchangingReplica(t), name: name, page: scraped(1), list: &peerList{self: name, peers: names},
		}
		r.SetScrapeTiming(testPollInterval, testFallback)
		r.SetPeerSource(r.list)
		replicas[i] = r
	}
	return replicas
}

// urlRanking returns a URL for which the replicas rank in the order of names.
func urlRanking(names ...string) string {
	for i := 0; ; i++ {
		url := fmt.Sprintf("http://10.0.0.1:%d/metrics", i)
		if slices.IsSortedFunc(names, func(a, b string) int {
			return cmp.Compare(rendezvousHash(url, "router/"+a), rendezvousHash(url, "router/"+b))
		}) {
			return url
		}
	}
}

// run polls and exchanges at the default intervals for d. It returns how often
// each replica scraped url, and resets the ages.
func (replicas scrapingReplicas) run(t testing.TB, url string, d time.Duration) []int {
	t.Helper()
	for _, r := range replicas {
		r.scrapes, r.oldest = 0, 0
	}
	for i := range int(d / testPollInterval) {
		time.Sleep(testPollInterval)
		for _, r := range replicas {
			if metrics := r.endpoint.GetMetrics(); !metrics.UpdateTime.IsZero() {
				r.oldest = max(r.oldest, time.Since(metrics.UpdateTime))
			}
			if r.NeedsScrape(r.endpoint, url) {
				require.NoError(t, r.poll(t, r.page))
				r.scrapes++
			}
		}
		if i%int(testSyncInterval/testPollInterval) != 0 {
			continue
		}
		for _, r := range replicas {
			for _, peer := range replicas {
				if peer != r {
					r.sync(t, peer.exchangingReplica)
				}
			}
		}
	}
	scrapes := make([]int, len(replicas))
	for i, r := range replicas {
		scrapes[i] = r.scrapes
	}
	return scrapes
}

// An extractor of two sources gets the shorter interval, which is the age of the
// peer list, and the longer fallback.
func TestSetScrapeTimingOfTwoSources(t *testing.T) {
	const fast, slow = 50 * time.Millisecond, time.Second
	for _, intervals := range [][]time.Duration{{fast, slow}, {slow, fast}} {
		r := newExchangingReplica(t)
		for _, interval := range intervals {
			r.SetScrapeTiming(interval, 2*interval)
		}
		assert.Equal(t, fast, r.exchange.replicas.interval, "%v", intervals)
		assert.Equal(t, 2*slow, r.exchange.replicas.fallback, "%v", intervals)
	}
}

func TestReplicasSplitTheURLs(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		replicas, without := newScrapingReplicas(t, "a", "b", "c", "d"), newScrapingReplicas(t, "a", "b", "c")
		owner := func(replicas scrapingReplicas, url string) string {
			var owners []string
			for _, r := range replicas {
				if r.NeedsScrape(r.endpoint, url) {
					owners = append(owners, r.name)
				}
			}
			assert.Len(t, owners, 1, url)
			return owners[0]
		}
		owned := make(map[string]int)
		for i := range 1000 {
			url := fmt.Sprintf("http://10.0.0.%d:8000/metrics", i)
			name := owner(replicas, url)
			owned[name]++
			if name != "d" {
				assert.Equal(t, name, owner(without, url), "a replica that leaves moves only its own URLs")
			}
		}
		for _, r := range replicas {
			assert.InDelta(t, 250, owned[r.name], 50, r.name)
			assert.Equal(t, 1, r.list.reads, "the peers are read once per polling interval, not per endpoint")
		}
	})
}

func TestNextReplicaReplacesASilentOwner(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		replicas := newScrapingReplicas(t, "a", "b", "c", "d")
		url := urlRanking("a", "b", "c", "d")
		assert.Equal(t, []int{40, 0, 0, 0}, replicas.run(t, url, 2*time.Second))

		// The owner is dead and still listed.
		scrapes := replicas[1:].run(t, url, 10*time.Second)
		assert.Greater(t, scrapes[0], 185, "the second replica scrapes at the full rate")
		assert.Less(t, scrapes[1]+scrapes[2], 10, "the others follow it")
		for _, r := range replicas[1:] {
			assert.LessOrEqual(t, r.oldest, testFallback+testPollInterval, r.name)
		}

		scrapes = replicas.run(t, url, 2*time.Second)
		assert.Equal(t, 40, scrapes[0])
		assert.Less(t, scrapes[1]+scrapes[2]+scrapes[3], 5, "the owner is back")
	})
}

func TestChangeOfOwnerLeavesNoGap(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		replicas := newScrapingReplicas(t, "new", "old", "other")
		url := urlRanking("new", "old", "other")
		known := replicas[1:]
		for _, r := range known {
			r.list.peers = []string{"old", "other"}
		}
		assert.Equal(t, []int{20, 0}, known.run(t, url, time.Second))

		// The new replica is discovered a second before its first scrape arrives.
		for _, r := range known {
			r.list.peers = []string{"new", "old", "other"}
		}
		assert.Equal(t, []int{20, 0}, known.run(t, url, time.Second), "the previous owner goes on")

		scrapes := replicas.run(t, url, time.Second)
		assert.Equal(t, 20, scrapes[0])
		assert.LessOrEqual(t, scrapes[1], 1)
		assert.Zero(t, scrapes[2])
		for _, r := range replicas[1:] {
			assert.Less(t, r.oldest, testFallback, r.name)
		}
	})
}

func TestReplicaWithAnotherMappingScrapesItself(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		replicas := newScrapingReplicas(t, "a", "b", "c")
		url := urlRanking("a", "b", "c")
		replicas[0].label("sglang")
		replicas[0].page = sourcemetrics.PrometheusMetricMap{
			"sglang:num_queue_reqs": gaugeFamily(7), "sglang:num_running_reqs": gaugeFamily(1), "sglang:token_usage": gaugeFamily(0),
		}
		scrapes := replicas.run(t, url, 10*time.Second)
		assert.Equal(t, 200, scrapes[0])
		assert.Greater(t, scrapes[1], 185, "the scrapes of a are of no use to b")
		assert.Less(t, scrapes[2], 5, "c follows b, although a scrape of a is often the latest")
		assert.LessOrEqual(t, replicas[2].oldest, testFallback+testPollInterval)
	})
}

func TestReplicaWithoutPeersScrapes(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		url := urlRanking("a", "b")
		for name, change := range map[string]func(r *shardingReplica){
			"no peers yet":                  func(r *shardingReplica) { r.list.peers = nil },
			"unknown ID":                    func(r *shardingReplica) { r.exchange.replicas.self = "" },
			"source with another extractor": func(r *shardingReplica) { r.exchange.replicas.fallback = 0 },
			"no peer discovery":             func(r *shardingReplica) { r.exchange.replicas = replicaSet{fallback: testFallback} },
			"endpoint without an add event": func(r *shardingReplica) { clear(r.exchange.endpoints) },
		} {
			r := newScrapingReplicas(t, "a", "b")[1]
			assert.False(t, r.NeedsScrape(r.endpoint, url), "a is the owner")
			r = newScrapingReplicas(t, "a", "b")[1]
			change(r)
			assert.True(t, r.NeedsScrape(r.endpoint, url), name)
		}
	})
}

func TestReplicaScrapesWhenImportsDoNotGetThrough(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		replicas := newScrapingReplicas(t, "a", "b")
		url := urlRanking("a", "b")
		a, b := replicas[0], replicas[1]
		var waited time.Duration
		for ; !b.NeedsScrape(b.endpoint, url) && waited < time.Minute; waited += testPollInterval {
			a.scrape(t, 1)
			b.hear(t, a.exchangingReplica) // arrives, but is never applied
			time.Sleep(testPollInterval)
		}
		assert.Equal(t, 2*testFallback+testPollInterval, waited)
	})
}
