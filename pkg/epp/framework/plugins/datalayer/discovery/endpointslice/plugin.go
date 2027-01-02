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

// Package endpointslice provides an EndpointDiscovery implementation that
// builds the endpoint datastore from Kubernetes EndpointSlices instead of Pods.
//
// The plugin owns no Kubernetes client or watch. It registers an EndpointSlice
// notification source scoped to its namespace and selector; the datalayer
// runtime binds that source to a controller manager and delivers deep-copied
// slice events to the plugin's extractor. The plugin only maps slices to
// endpoints.
package endpointslice

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"math"
	"net"
	"sort"
	"strconv"
	"strings"
	"sync"

	discoveryv1 "k8s.io/api/discovery/v1"
	"k8s.io/apimachinery/pkg/labels"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/validation"
	"sigs.k8s.io/controller-runtime/pkg/log"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/notifications"
	podutil "github.com/llm-d/llm-d-router/pkg/epp/util/pod"
)

const (
	PluginType = "endpointslice-discovery"
)

// params is the user-facing configuration, unmarshalled from the plugin's
// "parameters" block in the EPP config.
type params struct {
	// Namespace of the EndpointSlices. Required.
	Namespace string `json:"namespace"`
	// Selector is a label selector for the slices, for example
	// "kubernetes.io/service-name=my-service". Empty selects every slice in
	// the namespace.
	Selector string `json:"selector"`
	// PortName is the slice port to route to. Empty requires the slice to
	// declare exactly one port.
	PortName string `json:"portName"`
	// AddressType restricts discovery to "IPv4" or "IPv6" slices. Empty
	// accepts both, which works for single-stack Services; dual-stack
	// Services should set this to avoid duplicate or flipping endpoints.
	AddressType string `json:"addressType"`
	// DataParallelStartRankLabel names the slice label holding the slice's
	// index in a data-parallel group that spans slices. A rank endpoint's
	// RankIndex is index*ranksPerPort + localRank. Empty means every slice
	// starts at rank 0. Because Kubernetes EndpointSlice labels are
	// slice-scoped (individual endpoints carry no labels), slices with N > 1
	// must contain at most one usable endpoint when this is set.
	DataParallelStartRankLabel string `json:"dataParallelStartRankLabel"`
}

// EndpointSliceDiscovery implements EndpointDiscovery over EndpointSlices.
type EndpointSliceDiscovery struct {
	typedName                  fwkplugin.TypedName
	namespace                  string
	selector                   labels.Selector
	portName                   string
	addressType                discoveryv1.AddressType
	dataParallelStartRankLabel string

	// events carries slice changes from the extractor to Start, which applies
	// them on its own goroutine because DiscoveryNotifier is not
	// goroutine-safe.
	events chan sliceEvent
	// started is closed when Start begins, so the extractor never blocks on
	// a plugin whose Start was never called.
	started     chan struct{}
	startedOnce sync.Once
	// stopped is closed when Start returns, so the extractor never blocks on
	// a plugin that is no longer running.
	stopped     chan struct{}
	stoppedOnce sync.Once

	// slices is the current set of selected slices, keyed by name. Only the
	// Start goroutine touches it.
	slices map[types.NamespacedName]*discoveryv1.EndpointSlice
	// sliceErrors remembers the last invalid-configuration error logged for
	// each skipped slice so repeated reconciles do not spam logs. Only the
	// Start goroutine touches it.
	sliceErrors map[types.NamespacedName]string

	// endpoints holds the endpoints last applied to the datastore, keyed by
	// endpoint ID. reconcile diffs the newly computed set against it. mu
	// guards it because DumpState reads it concurrently with reconcile.
	mu        sync.RWMutex
	endpoints map[types.NamespacedName]*fwkdl.EndpointMetadata

	ready     chan struct{}
	readyOnce sync.Once
}

// sliceEvent is one slice change, produced by the extractor and applied by
// Start. done is closed once the change is applied to the datastore.
type sliceEvent struct {
	kind  fwkdl.EventType
	key   types.NamespacedName
	slice *discoveryv1.EndpointSlice // set for EventAddOrUpdate
	done  chan struct{}
}

var (
	_ fwkdl.EndpointDiscovery = (*EndpointSliceDiscovery)(nil)
	_ fwkdl.Registrant        = (*EndpointSliceDiscovery)(nil)
	_ fwkplugin.StateDumper   = (*EndpointSliceDiscovery)(nil)
)

// Factory is the plugin factory for endpointslice-discovery.
func Factory(name string, parameters *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
	p := params{}
	if parameters != nil {
		if err := parameters.Decode(&p); err != nil {
			return nil, fmt.Errorf("%s: failed to parse parameters: %w", PluginType, err)
		}
	}
	return newEndpointSliceDiscovery(name, p)
}

func newEndpointSliceDiscovery(name string, p params) (*EndpointSliceDiscovery, error) {
	if p.Namespace == "" {
		return nil, errors.New(PluginType + ": 'namespace' parameter is required")
	}
	sel, err := labels.Parse(p.Selector)
	if err != nil {
		return nil, fmt.Errorf("%s: invalid 'selector' %q: %w", PluginType, p.Selector, err)
	}
	var addrType discoveryv1.AddressType
	switch p.AddressType {
	case "":
	case string(discoveryv1.AddressTypeIPv4), string(discoveryv1.AddressTypeIPv6):
		addrType = discoveryv1.AddressType(p.AddressType)
	default:
		return nil, fmt.Errorf("%s: invalid 'addressType' %q: must be %q or %q",
			PluginType, p.AddressType, discoveryv1.AddressTypeIPv4, discoveryv1.AddressTypeIPv6)
	}
	if p.DataParallelStartRankLabel != "" {
		if errs := validation.IsQualifiedName(p.DataParallelStartRankLabel); len(errs) > 0 {
			return nil, fmt.Errorf("%s: invalid 'dataParallelStartRankLabel' %q: %s",
				PluginType, p.DataParallelStartRankLabel, strings.Join(errs, "; "))
		}
	}
	if name == "" {
		name = PluginType
	}
	return &EndpointSliceDiscovery{
		typedName:                  fwkplugin.TypedName{Type: PluginType, Name: name},
		namespace:                  p.Namespace,
		selector:                   sel,
		portName:                   p.PortName,
		addressType:                addrType,
		dataParallelStartRankLabel: p.DataParallelStartRankLabel,
		events:                     make(chan sliceEvent),
		started:                    make(chan struct{}),
		stopped:                    make(chan struct{}),
		slices:                     make(map[types.NamespacedName]*discoveryv1.EndpointSlice),
		sliceErrors:                make(map[types.NamespacedName]string),
		endpoints:                  make(map[types.NamespacedName]*fwkdl.EndpointMetadata),
		ready:                      make(chan struct{}),
	}, nil
}

func (d *EndpointSliceDiscovery) TypedName() fwkplugin.TypedName { return d.typedName }

// RegisterDependencies registers the EndpointSlice notification source,
// scoped to the configured namespace and selector, and the extractor that
// hands slice events to Start. The datalayer runtime owns the watch.
func (d *EndpointSliceDiscovery) RegisterDependencies(r fwkdl.Registrar) error {
	return r.Register(fwkdl.PendingRegistration{
		Owner:      d.typedName,
		SourceType: notifications.NotificationSourceType,
		Extractor:  &sliceExtractor{plugin: d},
		DefaultSource: notifications.NewK8sNotificationSource(
			notifications.NotificationSourceType,
			d.typedName.Name+"/endpointslice",
			endpointSliceGVK,
			notifications.WithNamespace(d.namespace),
			notifications.WithLabelSelector(d.selector),
		),
	})
}

// Ready returns a channel closed once the notification source's initial list
// has been applied to the datastore: the runtime calls the extractor's
// InitialSyncDone after every initial slice was extracted without error, and
// the extractor returns only after Start has applied its event.
func (d *EndpointSliceDiscovery) Ready() <-chan struct{} { return d.ready }

// markReady closes Ready once.
func (d *EndpointSliceDiscovery) markReady() {
	d.readyOnce.Do(func() { close(d.ready) })
}

// Start applies slice events from the extractor to notifier until ctx is
// cancelled.
func (d *EndpointSliceDiscovery) Start(ctx context.Context, notifier fwkdl.DiscoveryNotifier) error {
	d.startedOnce.Do(func() { close(d.started) })
	defer d.stoppedOnce.Do(func() { close(d.stopped) })
	for {
		select {
		case <-ctx.Done():
			return nil
		case ev := <-d.events:
			switch ev.kind {
			case fwkdl.EventAddOrUpdate:
				d.slices[ev.key] = ev.slice
			case fwkdl.EventDelete:
				delete(d.slices, ev.key)
			}
			d.reconcile(ctx, notifier)
			close(ev.done)
		}
	}
}

// emit hands an event to Start and waits until Start has applied it, so a
// successful Extract means the datastore reflects the slice. It returns an
// error instead of blocking when Start has not been called, so the
// notification controller's worker is never wedged; the controller retries
// the event.
func (d *EndpointSliceDiscovery) emit(ctx context.Context, ev sliceEvent) error {
	select {
	case <-d.started:
	default:
		return fmt.Errorf("%s: discovery is not running", PluginType)
	}
	ev.done = make(chan struct{})
	select {
	case d.events <- ev:
	case <-d.stopped:
		return fmt.Errorf("%s: discovery is not running", PluginType)
	case <-ctx.Done():
		return ctx.Err()
	}
	select {
	case <-ev.done:
		return nil
	case <-d.stopped:
		return fmt.Errorf("%s: discovery stopped before applying slice %s", PluginType, ev.key)
	case <-ctx.Done():
		return ctx.Err()
	}
}

// reconcile recomputes the endpoint set from the current slices and applies
// the difference from the previous reconcile.
func (d *EndpointSliceDiscovery) reconcile(ctx context.Context, notifier fwkdl.DiscoveryNotifier) {
	logger := log.FromContext(ctx).WithValues("plugin", PluginType)
	slices := make([]*discoveryv1.EndpointSlice, 0, len(d.slices))
	for _, s := range d.slices {
		slices = append(slices, s)
	}
	desired := d.endpointsFrom(ctx, slices)

	d.mu.Lock()
	previous := d.endpoints
	d.endpoints = desired
	d.mu.Unlock()

	// Delete departed endpoints and retained global endpoints whose old rank
	// overlaps a desired claim in the same LWS group before upserting incoming
	// ones, so consumers never observe duplicate global ranks during a handoff
	// or cyclic swap.
	var desiredGlobal map[string]map[int]struct{}
	for _, meta := range desired {
		if !meta.RankByHeader || meta.RankSpace != routing.DataParallelRankSpaceGlobal {
			continue
		}
		groupKey := podutil.DataParallelGroupKey(meta.Labels)
		if groupKey == "" {
			continue
		}
		if desiredGlobal == nil {
			desiredGlobal = make(map[string]map[int]struct{})
		}
		groupClaims := desiredGlobal[groupKey]
		if groupClaims == nil {
			groupClaims = make(map[int]struct{})
			desiredGlobal[groupKey] = groupClaims
		}
		groupClaims[meta.RankIndex] = struct{}{}
	}

	deletedIDs := make([]types.NamespacedName, 0, len(previous))
	deletedSet := make(map[types.NamespacedName]struct{})
	for id, old := range previous {
		next, active := desired[id]
		remove := !active
		if !remove && old.RankByHeader && old.RankSpace == routing.DataParallelRankSpaceGlobal {
			if oldGroup := podutil.DataParallelGroupKey(old.Labels); oldGroup != "" {
				claimChanged := !next.RankByHeader ||
					next.RankSpace != routing.DataParallelRankSpaceGlobal ||
					podutil.DataParallelGroupKey(next.Labels) != oldGroup ||
					next.RankIndex != old.RankIndex
				if claimChanged {
					if _, claimed := desiredGlobal[oldGroup][old.RankIndex]; claimed {
						remove = true
					}
				}
			}
		}
		if remove {
			deletedIDs = append(deletedIDs, id)
			deletedSet[id] = struct{}{}
		}
	}
	sort.Slice(deletedIDs, func(i, j int) bool { return deletedIDs[i].String() < deletedIDs[j].String() })
	for _, id := range deletedIDs {
		logger.V(logutil.DEFAULT).Info("deleting endpoint", "id", id.String())
		notifier.Delete(id)
	}

	ids := make([]types.NamespacedName, 0, len(desired))
	for id := range desired {
		ids = append(ids, id)
	}
	sort.Slice(ids, func(i, j int) bool { return ids[i].String() < ids[j].String() })
	for _, id := range ids {
		meta := desired[id]
		if _, deleted := deletedSet[id]; !deleted {
			if old, ok := previous[id]; ok && sameEndpoint(old, meta) {
				continue
			}
		}
		logger.V(logutil.DEFAULT).Info("upserting endpoint", "id", id.String(), "address", meta.Address, "port", meta.Port)
		notifier.Upsert(meta)
	}
}

func (d *EndpointSliceDiscovery) endpointsFrom(ctx context.Context, slices []*discoveryv1.EndpointSlice) map[types.NamespacedName]*fwkdl.EndpointMetadata {
	logger := log.FromContext(ctx).WithValues("plugin", PluginType)
	// Sort by AddressType before Name so that, when addressType is unset on a
	// dual-stack Service with hostnames, IPv4 deterministically wins over IPv6
	// instead of flipping with random slice suffixes.
	sort.Slice(slices, func(i, j int) bool {
		if slices[i].AddressType != slices[j].AddressType {
			return slices[i].AddressType < slices[j].AddressType
		}
		return slices[i].Name < slices[j].Name
	})

	out := make(map[types.NamespacedName]*fwkdl.EndpointMetadata)
	// Track endpoints by base identity (namespace/service.key) so two slices of
	// one Service with different data-parallel rank counts never mix unranked
	// and ranked IDs for the same endpoint.
	seen := make(map[string]struct{})
	claimedRanks := make(map[string]map[int]string)
	nextErrors := make(map[types.NamespacedName]string)
	recordSliceError := func(s *discoveryv1.EndpointSlice, err error) {
		sliceKey := types.NamespacedName{Namespace: s.Namespace, Name: s.Name}
		msg := err.Error()
		nextErrors[sliceKey] = msg
		if d.sliceErrors[sliceKey] != msg {
			logger.Error(err, "skipping slice with invalid data-parallel rank configuration", "slice", sliceKey.String())
		}
	}

	for _, s := range slices {
		if d.addressType != "" {
			if s.AddressType != d.addressType {
				logger.V(logutil.DEBUG).Info("skipping slice with non-matching addressType", "slice", s.Name, "addressType", s.AddressType, "want", d.addressType)
				continue
			}
		} else if s.AddressType != discoveryv1.AddressTypeIPv4 && s.AddressType != discoveryv1.AddressTypeIPv6 {
			logger.V(logutil.DEBUG).Info("skipping slice with unsupported addressType", "slice", s.Name, "addressType", s.AddressType)
			continue
		}
		port, ok := d.pickPort(s)
		if !ok {
			logger.V(logutil.DEBUG).Info("skipping slice without a matching port", "slice", s.Name, "portName", d.portName)
			continue
		}
		ranksPerPort, startRank, err := d.sliceRanks(s)
		if err != nil {
			recordSliceError(s, err)
			continue
		}
		usableEndpoints := make([]discoveryv1.Endpoint, 0, len(s.Endpoints))
		for _, ep := range s.Endpoints {
			if len(ep.Addresses) == 0 || !usable(ep) {
				continue
			}
			usableEndpoints = append(usableEndpoints, ep)
		}
		// Labels live on the EndpointSlice, not individual endpoints. With
		// dataParallelStartRankLabel set, multiple usable endpoints in one
		// slice would all be assigned the same global rank range (index*N), so
		// skip the slice and log a deduplicated error.
		if d.dataParallelStartRankLabel != "" && ranksPerPort > 1 && len(usableEndpoints) > 1 {
			recordSliceError(s, fmt.Errorf("slice has %d usable endpoints; dataParallelStartRankLabel %q requires at most one usable endpoint per slice",
				len(usableEndpoints), d.dataParallelStartRankLabel))
			continue
		}
		svc := s.Labels[discoveryv1.LabelServiceName]
		if svc == "" {
			svc = s.Name
		}
		for _, ep := range usableEndpoints {
			// The EndpointSlice API defines only the first address as meaningful.
			addr := ep.Addresses[0]
			key := addr
			if ep.Hostname != nil && *ep.Hostname != "" {
				key = *ep.Hostname
			}
			baseName := svc + "." + key
			baseKey := s.Namespace + "/" + baseName
			// An endpoint listed by two slices of one Service, as during slice
			// replacement, is reported once (from the first slice in sort order).
			if _, dup := seen[baseKey]; dup {
				continue
			}
			seen[baseKey] = struct{}{}
			if ranksPerPort == 1 {
				id := types.NamespacedName{Namespace: s.Namespace, Name: baseName}
				out[id] = &fwkdl.EndpointMetadata{
					ID:          id,
					Name:        id.Name,
					Address:     addr,
					Port:        port,
					MetricsHost: net.JoinHostPort(addr, port),
					Labels:      maps.Clone(s.Labels),
				}
				continue
			}
			rankSpace := routing.DataParallelRankSpaceLocal
			if d.dataParallelStartRankLabel != "" {
				rankSpace = routing.DataParallelRankSpaceGlobal
				if groupKey := podutil.DataParallelGroupKey(s.Labels); groupKey != "" {
					groupClaims := claimedRanks[groupKey]
					var overlapErr error
					for localRank := range ranksPerPort {
						globalRank := startRank + localRank
						if owner, exists := groupClaims[globalRank]; exists {
							overlapErr = fmt.Errorf("global rank %d overlaps with slice %q in data-parallel group %q", globalRank, owner, groupKey)
							break
						}
					}
					if overlapErr != nil {
						delete(seen, baseKey)
						recordSliceError(s, overlapErr)
						continue
					}
					if groupClaims == nil {
						groupClaims = make(map[int]string, ranksPerPort)
						claimedRanks[groupKey] = groupClaims
					}
					for localRank := range ranksPerPort {
						groupClaims[startRank+localRank] = s.Name
					}
				}
			}
			for localRank := range ranksPerPort {
				id := types.NamespacedName{Namespace: s.Namespace, Name: fmt.Sprintf("%s-rank-%d", baseName, localRank)}
				out[id] = &fwkdl.EndpointMetadata{
					ID:           id,
					Name:         baseName,
					Address:      addr,
					Port:         port,
					MetricsHost:  net.JoinHostPort(addr, port),
					Labels:       maps.Clone(s.Labels),
					RankIndex:    startRank + localRank,
					RankByHeader: true,
					RankSpace:    rankSpace,
				}
			}
		}
	}
	d.sliceErrors = nextErrors
	return out
}

func (d *EndpointSliceDiscovery) pickPort(s *discoveryv1.EndpointSlice) (string, bool) {
	if d.portName == "" {
		if len(s.Ports) != 1 || s.Ports[0].Port == nil {
			return "", false
		}
		return strconv.Itoa(int(*s.Ports[0].Port)), true
	}
	for _, p := range s.Ports {
		if p.Port != nil && p.Name != nil && *p.Name == d.portName {
			return strconv.Itoa(int(*p.Port)), true
		}
	}
	return "", false
}

// sliceRanks returns the number of data-parallel ranks each endpoint in s
// serves behind the selected port, from fwkdl.DataParallelSizeLocalAnnotation, and
// the global data-parallel rank of its first rank. A slice without the
// annotation has one rank starting at 0.
func (d *EndpointSliceDiscovery) sliceRanks(s *discoveryv1.EndpointSlice) (ranksPerPort, startRank int, err error) {
	value, ok := s.Annotations[fwkdl.DataParallelSizeLocalAnnotation]
	if !ok {
		return 1, 0, nil
	}
	n, err := strconv.Atoi(strings.TrimSpace(value))
	if err != nil || n < 1 || n > fwkdl.MaxDataParallelSizeLocal {
		return 0, 0, fmt.Errorf("slice annotation %q is %q, not an integer from 1 to %d",
			fwkdl.DataParallelSizeLocalAnnotation, value, fwkdl.MaxDataParallelSizeLocal)
	}
	if n == 1 {
		return 1, 0, nil
	}
	startRank, err = d.dataParallelStartRank(s, n)
	return n, startRank, err
}

func (d *EndpointSliceDiscovery) dataParallelStartRank(s *discoveryv1.EndpointSlice, ranksPerPort int) (int, error) {
	if d.dataParallelStartRankLabel == "" {
		return 0, nil
	}
	value, ok := s.Labels[d.dataParallelStartRankLabel]
	if !ok {
		return 0, fmt.Errorf("slice has no %q label", d.dataParallelStartRankLabel)
	}
	idx, err := strconv.Atoi(strings.TrimSpace(value))
	if err != nil || idx < 0 {
		return 0, fmt.Errorf("slice label %q is %q, not a non-negative integer", d.dataParallelStartRankLabel, value)
	}
	if idx > (math.MaxInt-ranksPerPort)/ranksPerPort {
		return 0, fmt.Errorf("slice label %q is %q, which overflows int with %d ranks per port", d.dataParallelStartRankLabel, value, ranksPerPort)
	}
	return idx * ranksPerPort, nil
}

func usable(ep discoveryv1.Endpoint) bool {
	if ep.Conditions.Terminating != nil && *ep.Conditions.Terminating {
		return false
	}
	// The EndpointSlice API asks consumers to treat an unset ready condition as ready.
	return ep.Conditions.Ready == nil || *ep.Conditions.Ready
}

func sameEndpoint(a, b *fwkdl.EndpointMetadata) bool {
	return a.Name == b.Name && a.Address == b.Address && a.Port == b.Port && a.MetricsHost == b.MetricsHost &&
		a.RankIndex == b.RankIndex && a.RankByHeader == b.RankByHeader && a.RankSpace == b.RankSpace &&
		maps.Equal(a.Labels, b.Labels)
}

// DumpState reports the endpoint identities from the last reconcile, never
// their addresses or labels, sorted and capped to
// fwkplugin.MaxDebugDumpEndpoints.
func (d *EndpointSliceDiscovery) DumpState() (json.RawMessage, error) {
	d.mu.RLock()
	names := make([]string, 0, len(d.endpoints))
	for id := range d.endpoints {
		names = append(names, id.String())
	}
	d.mu.RUnlock()
	return json.Marshal(fwkplugin.NewEndpointIdentitiesDump(names))
}
