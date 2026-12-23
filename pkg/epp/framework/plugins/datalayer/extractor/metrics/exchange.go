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
	"context"
	"fmt"
	"sync"
	"time"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	attrmetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/metrics"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/notifications"
)

// scrape is what an Extractor wrote to an endpoint after its replica scraped
// it, as replicas exchange it. A peer treats it as read-only.
type scrape struct {
	// Metrics is the endpoint's snapshot. Its times are on the clock of the
	// replica that scraped, so a peer only compares UpdateTime for equality.
	Metrics fwkdl.Metrics
	// Scalars holds the endpoint's scalar attributes by attribute key.
	Scalars map[string]float64
	// Age is the time from the scrape to its publication. One clock measures it,
	// so clock skew between replicas does not change it.
	Age time.Duration
}

func (s *scrape) Clone() fwkdl.Cloneable {
	clone := *s
	return &clone
}

// exchange tracks, per endpoint, which scrape an Extractor last applied.
type exchange struct {
	mu        sync.Mutex
	endpoints map[string]*exchangedEndpoint
}

type exchangedEndpoint struct {
	endpoint fwkdl.Endpoint
	// scraped is the snapshot of this replica's last scrape, or nil once a newer
	// scrape was imported. Only scraped is published, so an import never travels
	// further.
	scraped *fwkdl.Metrics
	// imported is the UpdateTime of the last import, on its publisher's clock.
	imported time.Time
}

func newExchange() *exchange {
	return &exchange{endpoints: make(map[string]*exchangedEndpoint)}
}

func (x *exchange) recordScrape(ep fwkdl.Endpoint, metrics *fwkdl.Metrics) {
	id := ep.GetMetadata().GetID().String()
	x.mu.Lock()
	defer x.mu.Unlock()
	if e := x.endpoints[id]; e != nil && e.endpoint == ep {
		e.scraped = metrics
	}
}

// endpointEvents receives the endpoint events of an Extractor, whose own
// Extract takes polls. The runtime collects cross-replica contributors from
// the endpoint sources, so it is also how the Extractor joins the exchange.
type endpointEvents struct {
	*Extractor
}

var (
	_ fwkdl.Registrant              = (*Extractor)(nil)
	_ fwkdl.CrossReplicaContributor = endpointEvents{}
	_ fwkdl.CrossReplicaImporter    = endpointEvents{}
)

// RegisterDependencies asks for endpoint events when scrapes are exchanged: an
// import names its endpoint, which this replica may never have scraped.
func (ext *Extractor) RegisterDependencies(r fwkdl.Registrar) error {
	if ext.exchange == nil {
		return nil
	}
	return r.Register(fwkdl.PendingRegistration{
		Owner:         ext.typedName,
		SourceType:    notifications.EndpointNotificationSourceType,
		Extractor:     endpointEvents{ext},
		DefaultSource: notifications.NewEndpointDataSource(notifications.EndpointNotificationSourceType, notifications.EndpointNotificationSourceType),
	})
}

// Extract tracks the live endpoint object of each endpoint.
func (e endpointEvents) Extract(_ context.Context, event fwkdl.EndpointEvent) error {
	if event.Endpoint == nil || event.Endpoint.GetMetadata() == nil {
		return nil
	}
	id := event.Endpoint.GetMetadata().GetID().String()
	x := e.exchange
	x.mu.Lock()
	defer x.mu.Unlock()
	current := x.endpoints[id]
	same := current != nil && current.endpoint == event.Endpoint
	switch event.Type {
	case fwkdl.EventAddOrUpdate:
		if !same {
			x.endpoints[id] = &exchangedEndpoint{endpoint: event.Endpoint}
		}
	case fwkdl.EventDelete:
		if same {
			delete(x.endpoints, id)
		}
	}
	return nil
}

// CrossReplicaState publishes the endpoints this replica scraped last.
func (ext *Extractor) CrossReplicaState() fwkdl.CrossReplicaSpec {
	return fwkdl.CrossReplicaSpec{
		StateKey:     fwkdl.StateKey("scrape:" + ext.typedName.Name),
		Ownership:    fwkdl.OwnershipSingleOwner,
		SyncDisabled: ext.exchange == nil,
		Read:         ext.readScrape,
		Aggregate:    youngest,
	}
}

func (ext *Extractor) readScrape(endpointID string) fwkdl.Cloneable {
	x := ext.exchange
	x.mu.Lock()
	defer x.mu.Unlock()
	e := x.endpoints[endpointID]
	if e == nil || e.scraped == nil {
		return nil
	}
	published := &scrape{
		Metrics: *e.scraped,
		Scalars: make(map[string]float64, len(ext.registry.scalarSlots)),
		Age:     time.Since(e.scraped.UpdateTime),
	}
	attrs := e.endpoint.GetAttributes()
	for key, slot := range ext.registry.scalarSlots {
		if value, ok := attrmetrics.ReadScalarMetricValue(attrs, slot.DataKey()); ok {
			published.Scalars[key] = float64(value)
		}
	}
	return published
}

// youngest returns the scrape with the smallest age, or an empty one. Two
// replicas publish an endpoint while it changes owner. Their ages are
// comparable, their clocks are not.
func youngest(values []any) any {
	best := &scrape{}
	for _, value := range values {
		s, ok := value.(*scrape)
		if ok && s.Metrics.Updated() && (!best.Metrics.Updated() || s.Age < best.Age) {
			best = s
		}
	}
	return best
}

// ImportCrossReplica applies a peer's scrape as if this replica had made it Age
// ago on its own clock, unless this replica scraped the endpoint since. The
// time is at most one sync interval, the longest a received value waits here,
// later than the real scrape. An unchanged scrape is not applied again, so its
// metrics go stale when its publisher stops scraping.
func (ext *Extractor) ImportCrossReplica(_ context.Context, endpointID string, peer any) error {
	in, ok := peer.(*scrape)
	if !ok {
		return fmt.Errorf("scrape of %s has unexpected type %T", endpointID, peer)
	}
	if !in.Metrics.Updated() {
		return nil
	}
	x := ext.exchange
	x.mu.Lock()
	defer x.mu.Unlock()
	e := x.endpoints[endpointID]
	if e == nil || in.Metrics.UpdateTime.Equal(e.imported) {
		return nil
	}
	mapping, ok := ext.registry.Get(getEngineTypeFromEndpoint(e.endpoint, ext.engineLabelKey))
	if !ok {
		return fmt.Errorf("no engine mapping for %s", endpointID)
	}
	e.imported = in.Metrics.UpdateTime
	at := time.Now().Add(-in.Age)
	if !at.After(e.endpoint.GetMetrics().UpdateTime) {
		return nil
	}
	metrics := in.Metrics
	metrics.UpdateTime = at
	metrics.ScalarSamples = fwkdl.RebaseScalarSamples(in.Metrics.ScalarSamples, mapping, in.Metrics.UpdateTime, at)
	e.endpoint.UpdateMetrics(&metrics)
	for key, value := range in.Scalars {
		ext.putScalarAttribute(e.endpoint, key, value)
	}
	e.scraped = nil
	return nil
}
