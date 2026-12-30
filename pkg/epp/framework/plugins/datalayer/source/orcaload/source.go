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

// Package orcaload reads the load that a model server reports in the headers of
// its responses, in the ORCA text format.
package orcaload

import (
	"context"
	"encoding/json"
	"fmt"
	"net"
	"sync"
	"sync/atomic"
	"time"

	"github.com/google/uuid"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/labels"
	k8stypes "k8s.io/apimachinery/pkg/types"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrloadsnapshot "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/loadsnapshot"
	sourcenotifications "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/notifications"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
)

const (
	// PluginType is the type of the plugin that reads load reports from
	// response headers.
	PluginType = "orca-load-source"

	// formatHeader asks the model server for a report and names its format.
	formatHeader = "endpoint-load-metrics-format"
	// reportHeader carries the report on the response.
	reportHeader = "endpoint-load-metrics"
	textFormat   = "TEXT"

	defaultStalenessTTL = 3 * time.Second
)

// Config configures orca-load-source.
type Config struct {
	// StalenessTTL sets the freshness lease stamped onto each LoadSnapshot.
	// Default: 3s.
	StalenessTTL *metav1.Duration `json:"stalenessTTL,omitempty"`

	// PodLabelSelector optionally restricts the reports to endpoints whose
	// labels match this Kubernetes label selector. Empty matches all endpoints.
	PodLabelSelector string `json:"podLabelSelector,omitempty"`

	// SyncCrossReplicaState shares the reports with the other EPP replicas when
	// dataLayer.crossReplica configures a syncer. Default: true.
	SyncCrossReplicaState *bool `json:"syncCrossReplicaState,omitempty"`
}

var (
	_ fwkdl.Registrant              = (*Source)(nil)
	_ fwkdl.EndpointExtractor       = (*Source)(nil)
	_ fwkdl.CrossReplicaContributor = (*Source)(nil)
	_ fwkdl.CrossReplicaImporter    = (*Source)(nil)
	_ fwkplugin.ProducerPlugin      = (*Source)(nil)
	_ fwkrh.PreRequest              = (*Source)(nil)
	_ fwkrh.ResponseHeaderProcessor = (*Source)(nil)
)

// Source asks each endpoint that it matches and that has one engine for a load
// report with every request, and publishes the latest one, its own or a peer's,
// as the endpoint's LoadSnapshot.
type Source struct {
	typedName fwkplugin.TypedName
	ttl       time.Duration
	selector  labels.Selector
	dataKey   fwkplugin.DataKey
	slot      *fwkdl.Slot[*fwkdl.DynamicAttribute]

	// share is whether the reports go to the other replicas. publisher names this run
	// of the source to them, and started is when it began.
	share     bool
	publisher string
	started   time.Time
	runsMu    sync.Mutex
	runs      map[string]peerRun // by sharedReport.Publisher

	mu sync.Mutex // serializes changes of loads
	// loads holds the *endpointLoad of each endpoint by its ID, nil for one that does
	// not match.
	loads sync.Map
}

type endpointLoad struct {
	endpoint fwkdl.Endpoint
	// gone is set when the source stops following the endpoint.
	gone atomic.Bool
	// own is the newest report that this replica read, and peer the newest one of the
	// other replicas. published is own as the peers get it.
	own, peer atomic.Pointer[attrloadsnapshot.LoadSnapshot]
	published atomic.Pointer[sharedReports]

	importMu sync.Mutex
	// imported holds sharedReport.Read of the last report from each peer.
	imported map[string]time.Duration
}

// oneEngine reports whether one engine is behind the endpoint's port. With several,
// vLLM's frontends combine their loads in other ways than the scrape does, and the
// header does not say which frontend wrote it.
func (l *endpointLoad) oneEngine() bool {
	return l.endpoint.GetMetrics().KVCacheUsageSeries == 1
}

// latest returns the newest report of all replicas. The time of a peer's report is an
// estimate that is late by the quickest delivery, so it counts as newer when it leads by
// more than peerMargin.
func (l *endpointLoad) latest() *attrloadsnapshot.LoadSnapshot {
	own, peer := l.own.Load(), l.peer.Load()
	if own == nil || peer != nil && peer.ObservedAt.Sub(own.ObservedAt) > peerMargin {
		return peer
	}
	return own
}

// offer stores snapshot if it is newer than the one there.
func offer(newest *atomic.Pointer[attrloadsnapshot.LoadSnapshot], snapshot *attrloadsnapshot.LoadSnapshot) {
	for {
		cur := newest.Load()
		if cur != nil && !snapshot.ObservedAt.After(cur.ObservedAt) {
			return
		}
		if newest.CompareAndSwap(cur, snapshot) {
			return
		}
	}
}

// Factory constructs an orca-load-source plugin instance.
func Factory(name string, rawParameters *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
	var cfg Config
	if rawParameters != nil {
		if err := rawParameters.Decode(&cfg); err != nil {
			return nil, fmt.Errorf("failed to parse parameters for plugin %q: %w", name, err)
		}
	}
	src, err := NewSource(name, cfg)
	if err != nil {
		return nil, fmt.Errorf("invalid parameters for plugin %q: %w", name, err)
	}
	return src, nil
}

// NewSource returns a Source with cfg.
func NewSource(name string, cfg Config) (*Source, error) {
	if name == "" {
		name = PluginType
	}
	ttl := defaultStalenessTTL
	if cfg.StalenessTTL != nil {
		if cfg.StalenessTTL.Duration <= 0 {
			return nil, fmt.Errorf("stalenessTTL must be > 0, got %v", cfg.StalenessTTL.Duration)
		}
		ttl = cfg.StalenessTTL.Duration
	}
	selector := labels.Everything()
	if cfg.PodLabelSelector != "" {
		var err error
		if selector, err = labels.Parse(cfg.PodLabelSelector); err != nil {
			return nil, fmt.Errorf("invalid podLabelSelector %q: %w", cfg.PodLabelSelector, err)
		}
	}
	dataKey := attrloadsnapshot.LoadSnapshotDataKey.WithNonEmptyProducerName(name)
	return &Source{
		typedName: fwkplugin.TypedName{Type: PluginType, Name: name},
		ttl:       ttl,
		selector:  selector,
		dataKey:   dataKey,
		slot:      fwkdl.NewSlot[*fwkdl.DynamicAttribute](dataKey),
		share:     cfg.SyncCrossReplicaState == nil || *cfg.SyncCrossReplicaState,
		publisher: uuid.NewString(),
		started:   time.Now(),
		runs:      make(map[string]peerRun),
	}, nil
}

// TypedName implements fwkplugin.Plugin.
func (s *Source) TypedName() fwkplugin.TypedName { return s.typedName }

// Produces declares the LoadSnapshot attribute attached to matching endpoints.
func (s *Source) Produces() map[fwkplugin.DataKey]any {
	return map[fwkplugin.DataKey]any{s.dataKey: attrloadsnapshot.LoadSnapshot{}}
}

// RegisterDependencies registers this source as an extractor of
// endpoint-notification-source, so it follows the endpoints without an explicit
// dataLayer.sources entry.
func (s *Source) RegisterDependencies(r fwkdl.Registrar) error {
	return r.Register(fwkdl.PendingRegistration{
		Owner:      s.TypedName(),
		SourceType: sourcenotifications.EndpointNotificationSourceType,
		Extractor:  s,
		DefaultSource: sourcenotifications.NewEndpointDataSource(
			sourcenotifications.EndpointNotificationSourceType,
			sourcenotifications.EndpointNotificationSourceType,
		),
	})
}

// Extract attaches the LoadSnapshot attribute to a matching endpoint and forgets
// the reports of one that is gone or stopped matching. A delayed delete does not
// touch a new endpoint with the same ID.
func (s *Source) Extract(_ context.Context, event fwkdl.EndpointEvent) error {
	if event.Endpoint == nil || event.Endpoint.GetMetadata() == nil {
		return nil
	}
	md := event.Endpoint.GetMetadata()
	s.mu.Lock()
	defer s.mu.Unlock()
	cur, _ := s.load(md.ID)
	matches := event.Type == fwkdl.EventAddOrUpdate && s.selector.Matches(labels.Set(md.Labels))
	switch {
	case matches:
		if cur != nil && cur.endpoint == event.Endpoint {
			return nil
		}
		next := &endpointLoad{endpoint: event.Endpoint, imported: make(map[string]time.Duration)}
		s.slot.Put(event.Endpoint.GetAttributes(), &fwkdl.DynamicAttribute{Get: func() fwkdl.Cloneable {
			snapshot := next.latest()
			if snapshot == nil || next.gone.Load() {
				return nil
			}
			return snapshot
		}})
		s.loads.Store(md.ID, next)
	case event.Type == fwkdl.EventAddOrUpdate:
		s.loads.Store(md.ID, (*endpointLoad)(nil))
	case cur == nil || cur.endpoint == event.Endpoint:
		s.loads.Delete(md.ID)
	default:
		return nil
	}
	if cur != nil {
		cur.gone.Store(true)
	}
	return nil
}

// load returns what the source holds for an endpoint, or nil when it does not match.
// known is whether its add event came.
func (s *Source) load(id k8stypes.NamespacedName) (cur *endpointLoad, known bool) {
	v, known := s.loads.Load(id)
	if !known {
		return nil, false
	}
	return v.(*endpointLoad), true
}

// loadOfEngine is load for an endpoint with one engine.
func (s *Source) loadOfEngine(id k8stypes.NamespacedName) (*endpointLoad, bool) {
	cur, _ := s.load(id)
	return cur, cur != nil && cur.oneEngine()
}

// PreRequest asks the model server for a report. A client that asks for one
// itself keeps its format.
func (s *Source) PreRequest(_ context.Context, request *fwksched.InferenceRequest, result *fwksched.SchedulingResult) error {
	if request == nil || request.Headers == nil || request.Headers[formatHeader] != "" || !s.targets(result) {
		return nil
	}
	request.Headers[formatHeader] = textFormat
	return nil
}

// targets reports whether the request goes to an endpoint whose report this
// source reads.
func (s *Source) targets(result *fwksched.SchedulingResult) bool {
	endpoint := result.PrimaryEndpoint()
	if endpoint == nil || endpoint.GetMetadata() == nil {
		return false
	}
	_, ok := s.loadOfEngine(endpoint.GetMetadata().ID)
	return ok
}

// ResponseHeader publishes the report of the picked endpoint. When the proxy
// went on to another one, the report is not about this endpoint.
func (s *Source) ResponseHeader(_ context.Context, _ *fwksched.InferenceRequest, response *fwkrh.Response, endpoint *fwkdl.EndpointMetadata) {
	if response == nil || endpoint == nil {
		return
	}
	header := response.Headers[reportHeader]
	if header == "" {
		return
	}
	if served, ok := metadata.ServedEndpoint(response.ReqMetadata); ok && served != net.JoinHostPort(endpoint.GetIPAddress(), endpoint.GetPort()) {
		return
	}
	cur, ok := s.loadOfEngine(endpoint.ID)
	if !ok {
		return
	}
	snapshot, ok := parseReport(header)
	if !ok {
		return
	}
	snapshot.ObservedAt, snapshot.StalenessTTL = time.Now(), s.ttl
	offer(&cur.own, snapshot)
}
