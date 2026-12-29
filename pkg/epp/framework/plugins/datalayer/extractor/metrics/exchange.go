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
	"bytes"
	"context"
	"encoding/gob"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"sync"
	"sync/atomic"
	"time"

	"github.com/cespare/xxhash/v2"
	"github.com/google/uuid"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	attrmetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/metrics"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/notifications"
)

const (
	// ageRenewal is the shortest time between two encodings of one scrape.
	ageRenewal = time.Second
	// receiptTTL is how long an endpoint remembers a publisher that no syncer
	// value names any more. A syncer's stateTTL has no upper bound, so a value
	// that is still held keeps its receipt, whatever its age.
	receiptTTL = time.Minute
)

// errEndpointNotReady is returned by ImportCrossReplica for an endpoint whose
// add event has not reached Extract yet; the runtime retries the import.
var errEndpointNotReady = errors.New("core-metrics-extractor: endpoint not registered yet")

// scrape holds the last valid value of each metric that one replica scraped from
// an endpoint, as replicas exchange it. Every duration in it was measured on the
// publisher's clock, so clock skew between replicas does not change it. Nothing
// but the encoding changes once a scrape is published.
type scrape struct {
	// Publisher names one run of an extractor. Sequence increases with each
	// scrape it publishes, so both together identify one fetch.
	Publisher string
	Sequence  uint64
	Endpoint  string
	// Replica is the peer discovery ID of the publisher, empty if it has none.
	Replica string
	// Mapping identifies the engine mapping the scrape was read with.
	Mapping uint64
	// Age is the time from the fetch to the encoding.
	Age time.Duration
	// Values holds the builtinMetrics, then the custom metrics of the mapping.
	Values []observation
	// ActiveModels and WaitingModels belong to the adapters value.
	ActiveModels, WaitingModels map[string]int

	// fetched is the time of the fetch on this replica's clock. For a peer's
	// scrape it is an estimate, see exchange.received.
	fetched time.Time

	encoding sync.Mutex
	encoded  []byte
}

// observation is the last valid value of a metric, or zero for a metric that was
// never observed.
type observation struct {
	Valid bool
	Value float64
	// Before is the time from the observation to the fetch of the scrape.
	Before time.Duration
}

// builtinMetric is the index in scrape.Values of a metric that any mapping can
// have.
type builtinMetric int

const (
	waitingQueue builtinMetric = iota
	deferredQueue
	runningRequests
	kvCacheUsage
	adapters // MaxActiveModels, with ActiveModels and WaitingModels
	blockSize
	effectiveBlockSize
	prefixMatchUnit
	numBlocks
	tokenCapacity
	offloadDetected

	builtinMetrics
)

var _ fwkdl.EncodedValue = (*scrape)(nil)

func (s *scrape) Clone() fwkdl.Cloneable { return s }

// Encoded returns the same bytes each time the scrape is published, so that
// publishing it again is no change to a peer that has it. Only a replica that
// first receives an old scrape needs its current age, so the age is renewed when
// it has doubled.
func (s *scrape) Encoded() ([]byte, error) {
	s.encoding.Lock()
	defer s.encoding.Unlock()
	age := time.Since(s.fetched)
	if s.encoded != nil && age < max(ageRenewal, 2*s.Age) {
		return s.encoded, nil
	}
	s.Age = age
	var buf bytes.Buffer
	if err := gob.NewEncoder(&buf).Encode(s); err != nil {
		return nil, err
	}
	s.encoded = buf.Bytes()
	return s.encoded, nil
}

// exchange shares the scrapes of one Extractor with the other replicas.
type exchange struct {
	publisher string
	sequence  atomic.Uint64
	// mappings identifies, across replicas, what decides the meaning of
	// scrape.Values.
	mappings map[*Mapping]uint64
	replicas replicaSet

	// mu guards the registrations, not the endpoints they hold.
	mu        sync.RWMutex
	endpoints map[string]*sharedEndpoint
}

// sharedEndpoint is one registration of an endpoint.
type sharedEndpoint struct {
	id       string
	endpoint fwkdl.Endpoint
	added    time.Time

	// mu orders the scrapes of this replica and of its peers: each reads and
	// writes the endpoint under it.
	mu sync.Mutex
	// mapping is the mapping of observed and own.
	mapping *Mapping
	// observed is when each value of the endpoint was observed, indexed as
	// scrape.Values.
	observed []time.Time
	// own is this replica's last scrape.
	own *scrape

	// published is own, or nil once a peer's later scrape was applied.
	published atomic.Pointer[scrape]

	receiptMu sync.Mutex
	receipts  map[string]receipt // by publisher
}

// receipt is the last scrape received from one publisher.
type receipt struct {
	replica  string
	mapping  uint64
	sequence uint64
	fetched  time.Time
	seen     time.Time
}

func newExchange(registry *MappingRegistry, filterByRank bool) (*exchange, error) {
	x := &exchange{
		publisher: uuid.NewString(),
		mappings:  make(map[*Mapping]uint64),
		endpoints: make(map[string]*sharedEndpoint),
	}
	for _, mapping := range registry.Mappings() {
		specs, err := json.Marshal(mapping)
		if err != nil {
			return nil, fmt.Errorf("identify engine mapping: %w", err)
		}
		x.mappings[mapping] = xxhash.Sum64String(fmt.Sprintf("%d %s %t %t", builtinMetrics, specs, mapping.dedupReplicas, filterByRank))
	}
	return x, nil
}

// mappingID identifies the mapping this replica reads the endpoint with. ok is
// false when it has none for the endpoint's engine.
func (ext *Extractor) mappingID(ep fwkdl.Endpoint) (id uint64, ok bool) {
	mapping, ok := ext.registry.Get(getEngineTypeFromEndpoint(ep, ext.engineLabelKey))
	return ext.exchange.mappings[mapping], ok
}

func (x *exchange) registered(id string) *sharedEndpoint {
	x.mu.RLock()
	defer x.mu.RUnlock()
	return x.endpoints[id]
}

// lock returns the registration of id with its lock held. It returns nil when
// there is none, or when the endpoint was replaced during the wait: what was
// scraped from the old endpoint must not reach the new one.
func (x *exchange) lock(id string) *sharedEndpoint {
	e := x.registered(id)
	if e == nil {
		return nil
	}
	e.mu.Lock()
	if x.registered(id) != e {
		e.mu.Unlock()
		return nil
	}
	return e
}

// lockEndpoint is lock for a scrape of ep, which may have been replaced since.
func (x *exchange) lockEndpoint(ep fwkdl.Endpoint) *sharedEndpoint {
	if ep.GetMetadata() == nil {
		return nil
	}
	e := x.lock(ep.GetMetadata().GetID().String())
	if e != nil && e.endpoint != ep {
		e.mu.Unlock()
		return nil
	}
	return e
}

func valueCount(mapping *Mapping) int {
	return int(builtinMetrics) + len(mapping.CustomMetrics)
}

// use drops what was observed with another mapping, and withdraws it from the
// other replicas. e.mu must be held.
func (e *sharedEndpoint) use(mapping *Mapping) {
	if e.mapping != mapping {
		e.mapping, e.observed, e.own = mapping, make([]time.Time, valueCount(mapping)), nil
		e.published.Store(nil)
	}
}

// publish makes the scrape that wrote m this replica's published one. values
// holds what it observed. A metric it did not observe keeps this replica's
// previous observation. e.mu must be held.
func (e *sharedEndpoint) publish(x *exchange, mapping *Mapping, m *fwkdl.Metrics, values []observation) {
	e.use(mapping)
	if e.own != nil && e.own.fetched.Equal(m.UpdateTime) {
		return // read again from a shared fetch
	}
	s := &scrape{
		Publisher: x.publisher,
		Sequence:  x.sequence.Add(1),
		Endpoint:  e.id,
		Replica:   x.replicas.self,
		Mapping:   x.mappings[mapping],
		Values:    values,
		fetched:   m.UpdateTime,
	}
	if values[adapters].Valid {
		s.ActiveModels, s.WaitingModels = m.ActiveModels, m.WaitingModels
	} else if e.own != nil {
		s.ActiveModels, s.WaitingModels = e.own.ActiveModels, e.own.WaitingModels
	}
	for i := range values {
		if values[i].Valid {
			e.observed[i] = s.fetched
		} else if e.own != nil && e.own.Values[i].Valid {
			values[i] = e.own.Values[i]
			values[i].Before += s.fetched.Sub(e.own.fetched)
		}
	}
	e.own = s
	e.published.Store(s)
}

// apply merges a peer's scrape into the endpoint. Of two observations of one
// metric the later stays, so applying a scrape twice, or after a later one,
// changes nothing. e.mu must be held.
func (e *sharedEndpoint) apply(ext *Extractor, mapping *Mapping, in *scrape) {
	e.use(mapping)
	m := *e.endpoint.GetMetrics()
	changed := false
	observedAt := in.fetched
	samples := fwkdl.NewScalarSampleUpdate(m.ScalarSamples, mapping, observedAt, len(mapping.CustomMetrics))
	for i, o := range in.Values {
		at := in.fetched.Add(-o.Before)
		if !o.Valid || !at.After(e.observed[i]) {
			continue
		}
		e.observed[i] = at
		changed = true
		if !at.Equal(observedAt) {
			observedAt = at
			samples = fwkdl.NewScalarSampleUpdate(samples.Result(), mapping, at, len(mapping.CustomMetrics))
		}
		switch metric := builtinMetric(i); metric {
		case waitingQueue:
			m.WaitingQueueSize = int(o.Value)
			samples.Observe(fwkdl.ScalarFieldWaitingQueueSize, o.Value)
			ext.putBuiltinScalarAttribute(e.endpoint, mapping, WaitingQueueSizeKey, o.Value)
		case deferredQueue:
			ext.putBuiltinScalarAttribute(e.endpoint, mapping, attrmetrics.DeferredQueueSizeKey, o.Value)
		case runningRequests:
			m.RunningRequestsSize = int(o.Value)
			samples.Observe(fwkdl.ScalarFieldRunningRequestsSize, o.Value)
			ext.putBuiltinScalarAttribute(e.endpoint, mapping, RunningRequestsSizeKey, o.Value)
		case kvCacheUsage:
			m.KVCacheUsagePercent = o.Value
			samples.Observe(fwkdl.ScalarFieldKVCacheUsagePercent, o.Value)
			ext.putBuiltinScalarAttribute(e.endpoint, mapping, KVCacheUsagePercentKey, o.Value)
		case adapters:
			m.MaxActiveModels, m.ActiveModels, m.WaitingModels = int(o.Value), in.ActiveModels, in.WaitingModels
		case blockSize:
			m.CacheBlockSize = int(o.Value)
		case effectiveBlockSize:
			m.CacheEffectiveBlockSize = int(o.Value)
		case prefixMatchUnit:
			m.CachePrefixMatchUnit = int(o.Value)
		case numBlocks:
			m.CacheNumBlocks = int(o.Value)
		case tokenCapacity:
			m.KvCacheMaxTokenCapacity = int(o.Value)
		case offloadDetected:
			m.KvCacheOffloadDetected = o.Value != 0
		default:
			key := mapping.CustomMetrics[metric-builtinMetrics].AttributeKey
			samples.ObserveCustom(key, o.Value)
			ext.putScalarAttribute(e.endpoint, key, o.Value)
		}
	}
	if !changed {
		return
	}
	m.ScalarSamples = samples.Result()
	if in.fetched.After(m.UpdateTime) {
		m.UpdateTime = in.fetched
	}
	e.endpoint.UpdateMetrics(&m)
}

// received returns when a peer fetched s, on this replica's clock: Age before s
// first arrived. The estimate is later than the fetch by the time s spent in
// transit. It is recorded per endpoint and publisher, so neither a repeated
// arrival nor the wait for the import changes it. ok is false for a scrape that
// arrives after a later one of its publisher. held are all values the syncer
// holds for the endpoint, s among them.
func (x *exchange) received(s *scrape, held []any, now time.Time) (fetched time.Time, ok bool) {
	fetched = now.Add(-s.Age)
	e := x.registered(s.Endpoint)
	if e == nil {
		return fetched, true
	}
	e.receiptMu.Lock()
	defer e.receiptMu.Unlock()
	last, known := e.receipts[s.Publisher]
	if known && s.Sequence <= last.sequence {
		last.seen = now
		e.receipts[s.Publisher] = last
		return last.fetched, s.Sequence == last.sequence
	}
	if !known {
		if e.receipts == nil {
			e.receipts = make(map[string]receipt)
		}
		for publisher, old := range e.receipts {
			if now.Sub(old.seen) > receiptTTL && !publishedBy(publisher, held) {
				delete(e.receipts, publisher)
			}
		}
	}
	e.receipts[s.Publisher] = receipt{replica: s.Replica, mapping: s.Mapping, sequence: s.Sequence, fetched: fetched, seen: now}
	return fetched, true
}

// publishedBy reports whether any of the values is a scrape of publisher.
func publishedBy(publisher string, values []any) bool {
	return slices.ContainsFunc(values, func(value any) bool {
		s, ok := value.(*scrape)
		return ok && s.Publisher == publisher
	})
}

// latest returns the scrape that was fetched last, or an empty one. Several
// replicas publish an endpoint while it changes owner, and the value of a
// replica that stopped stays until it expires. A replica that reads the endpoint
// with another mapping scrapes it as well, and its scrapes are left out here.
// Syncers call this as soon as a value arrives.
func (ext *Extractor) latest(values []any) any {
	x := ext.exchange
	best := &scrape{}
	now := time.Now()
	for _, value := range values {
		s, ok := value.(*scrape)
		if !ok || s.Sequence == 0 {
			continue
		}
		fetched := s.fetched
		if fetched.IsZero() {
			if fetched, ok = x.received(s, values, now); !ok {
				continue
			}
		}
		if e := x.registered(s.Endpoint); e != nil {
			if id, ok := ext.mappingID(e.endpoint); !ok || id != s.Mapping {
				continue
			}
		}
		if best.Sequence == 0 || fetched.After(best.fetched) {
			best = s.fetchedAt(fetched)
		}
	}
	return best
}

// fetchedAt returns s as fetched at the given time. s itself belongs to the
// syncer that decoded it.
func (s *scrape) fetchedAt(at time.Time) *scrape {
	if s.fetched.Equal(at) {
		return s
	}
	return &scrape{
		Publisher: s.Publisher, Sequence: s.Sequence, Endpoint: s.Endpoint, Replica: s.Replica, Mapping: s.Mapping, Age: s.Age,
		Values: s.Values, ActiveModels: s.ActiveModels, WaitingModels: s.WaitingModels,
		fetched: at,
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
			x.endpoints[id] = &sharedEndpoint{id: id, endpoint: event.Endpoint, added: time.Now()}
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
	if ext.exchange == nil {
		return fwkdl.CrossReplicaSpec{SyncDisabled: true}
	}
	return fwkdl.CrossReplicaSpec{
		StateKey:  fwkdl.StateKey(attrmetrics.ScrapeStateKeyPrefix + ext.typedName.Name),
		Ownership: fwkdl.OwnershipSingleOwner,
		Read:      ext.exchange.read,
		Aggregate: ext.latest,
	}
}

func (x *exchange) read(endpointID string) fwkdl.Cloneable {
	if e := x.registered(endpointID); e != nil {
		if s := e.published.Load(); s != nil {
			return s
		}
	}
	return nil
}

// ImportCrossReplica applies a peer's scrape as if this replica had made it. A
// scrape read with another mapping is ignored, as while one replica has not seen
// a label change yet.
func (ext *Extractor) ImportCrossReplica(_ context.Context, endpointID string, peer any) error {
	in, ok := peer.(*scrape)
	if !ok {
		return fmt.Errorf("scrape of %s has unexpected type %T", endpointID, peer)
	}
	if in.Sequence == 0 {
		return nil
	}
	e := ext.exchange.lock(endpointID)
	if e == nil {
		return errEndpointNotReady
	}
	defer e.mu.Unlock()
	mapping, ok := ext.registry.Get(getEngineTypeFromEndpoint(e.endpoint, ext.engineLabelKey))
	if !ok || in.Mapping != ext.exchange.mappings[mapping] || len(in.Values) != valueCount(mapping) {
		return nil
	}
	e.apply(ext, mapping, in)
	if own := e.published.Load(); own != nil && in.fetched.After(own.fetched) {
		e.published.Store(nil)
	}
	return nil
}
