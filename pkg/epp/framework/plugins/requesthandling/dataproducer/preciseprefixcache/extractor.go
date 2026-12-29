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

package preciseprefixcache

import (
	"context"
	"fmt"

	"k8s.io/apimachinery/pkg/labels"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	srckvevents "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/kvevents"
	sourcenotifications "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/notifications"
)

var (
	_ fwkdl.EndpointExtractor = &Producer{}
	_ fwkdl.EndpointExtractor = &blockSizeEndpointExtractor{}
	_ fwkdl.Registrant        = &Producer{}
)

// managesPerPodSubscribers reports whether this producer opens and retires
// per-pod KV-event subscribers on endpoint lifecycle events.
func (p *Producer) managesPerPodSubscribers() bool {
	kc := p.kvEventsConfig
	return p.sharedEvents == nil && kc != nil && kc.DiscoverPods && kc.PodDiscoveryConfig != nil && kc.ZMQEndpoint == ""
}

// blockSizeEndpointExtractor tracks endpoint add/update/delete events for
// blockSizeTracker without opening or closing per-pod ZMQ subscribers. It is
// registered when the producer uses kvEventsSourceRef, a global zmqEndpoint,
// or discoverPods: false so pods removed during rollouts leave the tracker.
type blockSizeEndpointExtractor struct {
	producer *Producer
}

func (e *blockSizeEndpointExtractor) TypedName() plugin.TypedName {
	return e.producer.TypedName()
}

func (e *blockSizeEndpointExtractor) Extract(ctx context.Context, event fwkdl.EndpointEvent) error {
	e.producer.extractEndpointBlockSize(ctx, event)
	return nil
}

// RegisterDependencies requests endpoint events. When per-pod discovery is
// active the producer itself handles subscriptions and block-size tracking;
// otherwise a lightweight block-size extractor tracks endpoint lifecycle so
// removed pods do not stay pinned in blockSizeTracker.
func (p *Producer) RegisterDependencies(r fwkdl.Registrar) error {
	var extractor fwkdl.EndpointExtractor = p
	if !p.managesPerPodSubscribers() {
		extractor = &blockSizeEndpointExtractor{producer: p}
	}
	return r.Register(fwkdl.PendingRegistration{
		Owner:      p.TypedName(),
		SourceType: sourcenotifications.EndpointNotificationSourceType,
		Extractor:  extractor,
		DefaultSource: sourcenotifications.NewEndpointDataSource(
			sourcenotifications.EndpointNotificationSourceType, sourcenotifications.EndpointNotificationSourceType),
	})
}

func (p *Producer) extractEndpointBlockSize(ctx context.Context, event fwkdl.EndpointEvent) {
	meta := event.Endpoint.GetMetadata()
	if meta == nil || meta.ID.Name == "" {
		return
	}
	matchesSelector := p.podSelector == nil || p.podSelector.Matches(labels.Set(meta.Labels))
	switch {
	case event.Type == fwkdl.EventAddOrUpdate && matchesSelector:
		p.observeEndpointBlockSize(ctx, p.indexPodIdentifier(meta), event.Endpoint.GetMetrics())
	case event.Type == fwkdl.EventAddOrUpdate || event.Type == fwkdl.EventDelete:
		p.removeEndpointBlockSize(ctx, p.indexPodIdentifier(meta))
	}
}

// Extract subscribes matching endpoints to per-pod KV events when discovery is
// enabled and keeps blockSizeTracker aligned with endpoint lifecycle. Deleted
// endpoints and endpoints that stop matching lose their subscriber and cached
// index entries.
func (p *Producer) Extract(ctx context.Context, event fwkdl.EndpointEvent) error {
	p.extractEndpointBlockSize(ctx, event)
	if p.sharedEvents != nil || !p.kvEventsConfig.DiscoverPods || p.kvEventsConfig.PodDiscoveryConfig == nil {
		return nil
	}
	meta := event.Endpoint.GetMetadata()
	if meta == nil || meta.ID.Name == "" {
		return nil
	}

	logger := log.FromContext(ctx).WithName(p.typedName.String())
	endpointKey := meta.ID.String()

	matchesSelector := p.podSelector == nil || p.podSelector.Matches(labels.Set(meta.Labels))
	switch {
	case event.Type == fwkdl.EventAddOrUpdate && matchesSelector:
		return p.ensureSubscriber(ctx, meta)
	case event.Type == fwkdl.EventAddOrUpdate || event.Type == fwkdl.EventDelete:
		removed := p.subscribersManager.RemoveSubscriber(ctx, endpointKey)
		if !removed && event.Type == fwkdl.EventAddOrUpdate {
			return nil
		}
		logger.V(logging.DEBUG).Info("Removed KV-events subscriber", "endpoint", endpointKey)
	}
	return nil
}

// ensureSubscriber idempotently installs a KV-events subscriber for the given
// endpoint, dialing SocketPort + RankIndex to match standard inference-engine port offsetting
// (one ZMQ PUB socket per DP rank on the same pod IP), the endpoint's ZMQPort
// when discovery sets one, or SocketPort + the global DP rank reported by the
// engine's GetServerInfo server when GrpcBasePort is set. A ZMQPort endpoint
// receives live events only, without replay or snapshot; a rank reporting no
// KV-event source gets no subscriber.
func (p *Producer) ensureSubscriber(ctx context.Context, meta *fwkdl.EndpointMetadata) error {
	if meta == nil || meta.Address == "" {
		return nil
	}
	endpointKey := meta.ID.String()
	logger := log.FromContext(ctx).WithName(p.typedName.String())
	if meta.ZMQPort == 0 && p.kvEventsConfig.PodDiscoveryConfig.GrpcBasePort > 0 {
		srckvevents.ReconcileSubscriberGRPC(p.subscriberCtx, p.subscribersManager, meta, p.kvEventsConfig)
		return nil
	}

	zmqEndpoint, snapshotEndpoint := p.subscriberEndpoints(meta)
	sourceEndpoint := p.indexPodIdentifier(meta)

	// subscriberCtx is plugin-lifetime; caller ctx would tear subscribers
	// down on request completion.
	if err := p.subscribersManager.EnsureSubscriber(p.subscriberCtx, endpointKey,
		sourceEndpoint, zmqEndpoint, snapshotEndpoint, p.kvEventsConfig.TopicFilter, true); err != nil {
		logger.Error(err, "Failed to ensure KV-events subscriber for endpoint",
			"endpoint", endpointKey, "address", meta.Address)
		return fmt.Errorf("ensure subscriber for %s: %w", endpointKey, err)
	}
	logger.V(logging.DEBUG).Info("Ensured KV-events subscriber",
		"endpoint", endpointKey, "zmq", zmqEndpoint, "snapshot", snapshotEndpoint)
	return nil
}

// subscriberEndpoints returns the endpoint's KV-events and snapshot socket
// addresses.
func (p *Producer) subscriberEndpoints(meta *fwkdl.EndpointMetadata) (zmqEndpoint, snapshotEndpoint string) {
	return srckvevents.SubscriberEndpoints(meta, p.kvEventsConfig.PodDiscoveryConfig)
}
