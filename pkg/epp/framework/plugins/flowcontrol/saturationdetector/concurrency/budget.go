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

package concurrency

import (
	"math"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

// budgetReplicas returns the replica count dynamicBudget divides request capacity by: the
// syncer's live count, else the last count it reported, else expectedReplicas, else 1.
// The syncer and the in-flight load producer are resolved from the handle on use because
// the syncer is set on the handle, and a default producer is added to it, after the
// detector is instantiated.
func (d *detector) budgetReplicas() int {
	replicas := 1
	if d.handle != nil {
		if counter, ok := d.handle.CrossReplicaSyncer().(datalayer.ReplicaCounter); ok {
			if count, ok := counter.ActiveReplicas(); ok && count > 0 {
				d.observedReplicas.Store(int64(count))
			}
		}
	}
	if observed := d.observedReplicas.Load(); observed > 0 {
		replicas = int(observed)
	} else if d.config.expectedReplicas > 0 {
		replicas = d.config.expectedReplicas
	}
	if previous := d.appliedReplicas.Swap(int64(replicas)); previous != int64(replicas) {
		d.logger.Info("Dividing request capacity across EPP replicas", "replicas", replicas,
			"maxConcurrency", d.config.maxConcurrency, "effectiveMaxConcurrency", d.requestShare(d.config.maxConcurrency, replicas))
	}
	metrics.RecordFlowControlRequestBudget(d.typedName.Name, d.requestShare(d.config.maxConcurrency, replicas), replicas)
	return replicas
}

// requestShare returns this replica's share of an endpoint's request capacity. Shares round
// up so they never sum below the capacity, and are at least 1.
func (d *detector) requestShare(capacity int64, replicas int) int64 {
	share := math.Ceil(float64(capacity) / float64(replicas) * d.config.budgetOversubscription)
	return max(int64(share), 1)
}

// localRequests returns this replica's own in-flight requests on an endpoint, and false when
// the in-flight load producer does not report local load.
func (d *detector) localRequests(meta *datalayer.EndpointMetadata) (int64, bool) {
	if meta == nil || d.handle == nil {
		return 0, false
	}
	reader := d.localLoad.Load()
	if reader == nil {
		r, ok := d.handle.Plugin(d.inFlightLoadProducerName).(datalayer.LocalInFlightLoadReader)
		if !ok {
			if d.localLoadMissing.CompareAndSwap(false, true) {
				d.logger.Info("In-flight load producer does not report local load; dynamicBudget compares the "+
					"divided request capacity against the endpoint attribute, which may include peer load",
					"inFlightLoadProducer", d.inFlightLoadProducerName)
			}
			return 0, false
		}
		d.localLoad.Store(&r)
		reader = &r
	}
	requests, _ := (*reader).LocalInFlightLoad(meta.ID.String())
	return requests, true
}
