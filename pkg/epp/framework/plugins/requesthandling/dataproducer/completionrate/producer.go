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

// Package completionrate provides a DataProducer that counts the requests
// routed by the EPP that finish on each endpoint and publishes the rate as the
// endpoint's CompletionRate attribute.
package completionrate

import (
	"context"
	"encoding/json"
	"fmt"
	"slices"
	"sync"
	"time"

	"sigs.k8s.io/controller-runtime/pkg/log"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	sourcenotifications "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/notifications"
	completionrateconstants "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/completionrate/constants"
)

// CompletionRateProducerType is the plugin type registered with the framework.
const CompletionRateProducerType = completionrateconstants.CompletionRateProducerType

// Config configures the completion-rate producer.
type Config struct {
	// SyncCrossReplicaState controls whether this producer's completion rate is
	// summed across EPP replicas when a cross-replica syncer is configured.
	// Unset defaults to true; set false to keep the rate local to this replica.
	SyncCrossReplicaState *bool `json:"syncCrossReplicaState,omitempty"`
}

var (
	_ fwkrh.DataProducer                = &Producer{}
	_ fwkrh.ResponseBodyProcessor       = &Producer{}
	_ datalayer.EndpointExtractor       = (*Producer)(nil)
	_ datalayer.Registrant              = &Producer{}
	_ datalayer.CrossReplicaContributor = (*Producer)(nil)
)

// Producer counts the requests that finish on each endpoint.
type Producer struct {
	typedName             fwkplugin.TypedName
	dk                    fwkplugin.DataKey
	completionTracker     *completionTracker
	syncCrossReplicaState bool
	// registeredEndpoints maps endpoint ID to the endpoint whose add installed
	// the attribute, so a stale delete for a replaced endpoint is ignored.
	registeredEndpoints sync.Map
}

// Factory builds a Producer from raw plugin parameters.
func Factory(name string, decoder *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
	cfg := Config{}
	if decoder != nil {
		if err := decoder.Decode(&cfg); err != nil {
			return nil, fmt.Errorf("failed to decode %s parameters: %w", CompletionRateProducerType, err)
		}
	}
	syncCrossReplicaState := true
	if cfg.SyncCrossReplicaState != nil {
		syncCrossReplicaState = *cfg.SyncCrossReplicaState
	}
	return &Producer{
		typedName:             fwkplugin.TypedName{Type: CompletionRateProducerType, Name: name},
		dk:                    attrconcurrency.CompletionRateDataKey.WithNonEmptyProducerName(name),
		completionTracker:     newCompletionTracker(),
		syncCrossReplicaState: syncCrossReplicaState,
	}, nil
}

// TypedName returns the type and name of the plugin.
func (p *Producer) TypedName() fwkplugin.TypedName {
	return p.typedName
}

// Produces declares the CompletionRate attribute key written by this producer.
func (p *Producer) Produces() map[fwkplugin.DataKey]any {
	return map[fwkplugin.DataKey]any{p.dk: attrconcurrency.CompletionRate{}}
}

// Produce is a no-op: the attribute is installed per endpoint in Extract and
// read live.
func (p *Producer) Produce(_ context.Context, _ *fwksched.InferenceRequest, _ []fwksched.Endpoint) error {
	return nil
}

// RegisterDependencies subscribes the producer to endpoint add and delete events.
func (p *Producer) RegisterDependencies(r datalayer.Registrar) error {
	return r.Register(datalayer.PendingRegistration{
		Owner:         p.TypedName(),
		SourceType:    sourcenotifications.EndpointNotificationSourceType,
		Extractor:     p,
		DefaultSource: sourcenotifications.NewEndpointDataSource(sourcenotifications.EndpointNotificationSourceType, sourcenotifications.EndpointNotificationSourceType),
	})
}

// Extract registers an added endpoint's window and installs its CompletionRate
// attribute, which reads the window live; a delete drops the window.
func (p *Producer) Extract(ctx context.Context, event datalayer.EndpointEvent) error {
	if event.Endpoint == nil || event.Endpoint.GetMetadata() == nil {
		return nil
	}
	id := event.Endpoint.GetMetadata().ID.String()
	switch event.Type {
	case datalayer.EventDelete:
		// Assumes the datalayer delivers the same Endpoint pointer for the delete
		// as for the preceding add.
		if registered, ok := p.registeredEndpoints.Load(id); ok && registered != event.Endpoint {
			log.FromContext(ctx).V(logutil.DEFAULT).Info("Ignoring stale delete for replaced endpoint", "endpoint", id)
			break
		}
		p.registeredEndpoints.Delete(id)
		p.completionTracker.delete(id)
	case datalayer.EventAddOrUpdate:
		p.registeredEndpoints.Store(id, event.Endpoint)
		window := p.completionTracker.add(id)
		event.Endpoint.GetAttributes().Put(p.dk, &datalayer.DynamicAttribute{
			Get: func() datalayer.Cloneable {
				return &attrconcurrency.CompletionRate{CompletionsPerSecond: window.rate(time.Now())}
			},
		})
	}
	return nil
}

// CrossReplicaState sums the completion rate across EPP replicas.
func (p *Producer) CrossReplicaState() datalayer.CrossReplicaSpec {
	return datalayer.CrossReplicaSpec{
		StateKey:     datalayer.StateKey("completionrate:" + p.typedName.Name),
		AttributeKey: p.dk,
		SyncDisabled: !p.syncCrossReplicaState,
		Read: func(endpointID string) datalayer.Cloneable {
			return &attrconcurrency.CompletionRate{CompletionsPerSecond: p.completionTracker.rate(endpointID, time.Now())}
		},
		Aggregate: func(values []any) any {
			total := &attrconcurrency.CompletionRate{}
			for _, v := range values {
				if cr, ok := v.(*attrconcurrency.CompletionRate); ok {
					total.CompletionsPerSecond += cr.CompletionsPerSecond
				}
			}
			return total
		},
	}
}

// ResponseBody counts a completion on each endpoint the request was sent to.
// The endpoint chosen by the prefill profile finishes its part of the request
// at the first chunk, unless another profile of the request also uses it; every
// other endpoint finishes at the end of the stream. A route that skips response
// processing closes the stream at dispatch, so its request is not counted.
func (p *Producer) ResponseBody(_ context.Context, request *fwksched.InferenceRequest, resp *fwkrh.Response, _ *datalayer.EndpointMetadata) {
	if request == nil || resp == nil || request.RequestID == "" || request.SchedulingResult == nil {
		return
	}
	if resp.TerminationCause == fwkrh.TerminationCauseNotObserved {
		return
	}
	result := request.SchedulingResult
	if resp.StartOfStream {
		if eid, ok := primaryEndpointID(result.ProfileResults[result.PrefillProfileName]); ok && !usedByOtherProfile(result, eid) {
			p.completionTracker.record(eid, time.Now())
		}
	}
	if resp.EndOfStream {
		p.recordEndOfStreamCompletions(result)
	}
}

// recordEndOfStreamCompletions records one completion on each endpoint the
// request was sent to, except the prefill endpoint, which finishes at the first
// chunk. An endpoint chosen by several profiles is counted once.
func (p *Producer) recordEndOfStreamCompletions(result *fwksched.SchedulingResult) {
	now := time.Now()
	var buf [4]string
	recorded := buf[:0]
	for profileName, profileResult := range result.ProfileResults {
		if profileName == result.PrefillProfileName {
			continue
		}
		eid, ok := primaryEndpointID(profileResult)
		if !ok || slices.Contains(recorded, eid) {
			continue
		}
		recorded = append(recorded, eid)
		p.completionTracker.record(eid, now)
	}
}

// usedByOtherProfile reports whether a profile other than prefill sent the
// request to the endpoint.
func usedByOtherProfile(result *fwksched.SchedulingResult, endpointID string) bool {
	for profileName, profileResult := range result.ProfileResults {
		if profileName == result.PrefillProfileName {
			continue
		}
		if eid, ok := primaryEndpointID(profileResult); ok && eid == endpointID {
			return true
		}
	}
	return false
}

// primaryEndpointID returns the ID of the endpoint a profile's request was sent to.
func primaryEndpointID(profileResult *fwksched.ProfileRunResult) (string, bool) {
	if profileResult == nil || len(profileResult.TargetEndpoints) == 0 {
		return "", false
	}
	endpoint := profileResult.TargetEndpoints[0]
	if endpoint == nil || endpoint.GetMetadata() == nil {
		return "", false
	}
	return endpoint.GetMetadata().ID.String(), true
}
