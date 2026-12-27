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
	"slices"
	"sync"
	"sync/atomic"
	"time"

	"github.com/cespare/xxhash/v2"
	"k8s.io/apimachinery/pkg/types"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
)

// replicaSet holds the EPP replicas that split the scrapes between them.
type replicaSet struct {
	// interval is the time between two scrapes of an endpoint. fallback is the age
	// at which a peer's scrape no longer replaces one of this replica; zero means
	// that every replica scrapes.
	interval, fallback time.Duration

	source fwkdl.PeerSource
	self   string // empty when the peer discovery does not report it

	mu     sync.Mutex // held to refresh cached
	cached atomic.Pointer[peerSnapshot]
}

type peerSnapshot struct {
	peers  []string
	readAt time.Time
}

// peerIDs returns the peers, which are read once per interval for all endpoints.
func (r *replicaSet) peerIDs(now time.Time) []string {
	if snap := r.cached.Load(); snap != nil && now.Sub(snap.readAt) < r.interval {
		return snap.peers
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if snap := r.cached.Load(); snap != nil && now.Sub(snap.readAt) < r.interval {
		return snap.peers
	}
	raw := r.source.Peers()
	peers := make([]string, len(raw))
	for i, peer := range raw {
		peers[i] = peer.ID.String()
	}
	r.cached.Store(&peerSnapshot{peers: peers, readAt: now})
	return peers
}

var _ fwkdl.ScrapeSharer = (*Extractor)(nil)

// SharesScrapes implements fwkdl.ScrapeSharer.
func (ext *Extractor) SharesScrapes() bool { return ext.exchange != nil }

// SetScrapeTiming implements fwkdl.ScrapeSharer. An extractor of several sources
// reads the peers at the pace of the fastest and falls back at the pace of the
// slowest.
func (ext *Extractor) SetScrapeTiming(interval, fallback time.Duration) {
	r := &ext.exchange.replicas
	if r.interval == 0 || interval < r.interval {
		r.interval = interval
	}
	r.fallback = max(r.fallback, fallback)
}

// SetPeerSource implements fwkdl.ScrapeSharer.
func (ext *Extractor) SetPeerSource(source fwkdl.PeerSource) {
	r := &ext.exchange.replicas
	r.source = source
	if id := source.SelfID(); id != (types.NamespacedName{}) {
		r.self = id.String()
	}
	r.cached.Store(nil)
}

// NeedsScrape implements fwkdl.ScrapeSharer.
//
// A rendezvous hash of the URL ranks the replicas. The first one, the owner of
// the endpoint, always scrapes. Every other replica leaves the endpoint to those
// that rank before it, and scrapes only when the last scrape it got from them is
// older than the fallback. So when the owner dies the second replica replaces
// it, and the rest follow the second. A replica that gets nothing, or only
// scrapes read with another engine mapping, scrapes for itself.
//
// The age is measured on this replica's clock, from the registration of the
// endpoint until the first scrape arrives. A change of owner does not reset it:
// the previous owner goes on until it gets a scrape of the new one. An arrived
// scrape is applied at the next sync, so metrics twice as old as the fallback
// mean that nothing gets through, and this replica scrapes as well.
func (ext *Extractor) NeedsScrape(ep fwkdl.Endpoint, url string) bool {
	return ext.needsScrape(ep, url, time.Now())
}

func (ext *Extractor) needsScrape(ep fwkdl.Endpoint, url string, now time.Time) bool {
	x := ext.exchange
	self, fallback := x.replicas.self, x.replicas.fallback
	if self == "" || fallback == 0 {
		return true
	}
	own := rendezvousHash(url, self)
	ranksBefore := func(replica string) bool {
		hash := rendezvousHash(url, replica)
		return hash < own || (hash == own && replica < self)
	}
	if !slices.ContainsFunc(x.replicas.peerIDs(now), ranksBefore) {
		return true
	}
	mapping, ok := ext.mappingID(ep)
	e := x.registered(ep.GetMetadata().GetID().String())
	if !ok || e == nil {
		return true
	}
	if updated := ep.GetMetrics().UpdateTime; now.Sub(updated) > 2*fallback && now.Sub(e.added) > 2*fallback {
		return true
	}
	last := e.added
	e.receiptMu.Lock()
	defer e.receiptMu.Unlock()
	for _, r := range e.receipts {
		if r.mapping == mapping && r.fetched.After(last) && r.replica != "" && ranksBefore(r.replica) {
			last = r.fetched
		}
	}
	return now.Sub(last) > fallback
}

// rendezvousHash ranks replica for the endpoint at url, the lowest first.
func rendezvousHash(url, replica string) uint64 {
	var digest xxhash.Digest
	digest.Reset()
	_, _ = digest.WriteString(url)
	_, _ = digest.WriteString("\x00")
	_, _ = digest.WriteString(replica)
	return digest.Sum64()
}
