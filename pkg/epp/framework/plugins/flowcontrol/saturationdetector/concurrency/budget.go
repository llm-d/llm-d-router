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

type localLoadSource struct {
	reader datalayer.LocalInFlightLoadReader
}

// budgetDivision returns the replica count to divide request capacity by and whether
// the share applies. The syncer's live count wins, else the last count it reported,
// else expectedReplicas. divide is false until one of those is available: until then
// the detector keeps the full limit and the aggregate in-flight load, matching
// dynamicBudget:false for that path. The syncer and the in-flight load producer are
// resolved from the handle on use because the syncer is set on the handle, and a
// default producer is added to it, after the detector is instantiated.
func (d *detector) budgetDivision() (replicas int, divide bool) {
	if d.handle != nil {
		syncer := d.handle.CrossReplicaSyncer()
		if counter, ok := syncer.(datalayer.ReplicaCounter); ok {
			if count, ok := counter.ActiveReplicas(); ok && count > 0 {
				if d.observedReplicas.Load() != int64(count) {
					d.observedReplicas.Store(int64(count))
				}
			} else if d.observedReplicas.Load() == 0 {
				d.logReplicaCountUnavailable("cross-replica syncer has no live replica count yet")
			}
		} else if syncer != nil {
			d.logReplicaCountUnavailable("cross-replica syncer does not implement ReplicaCounter")
		} else {
			d.logReplicaCountUnavailable("no cross-replica syncer configured")
		}
	}
	if observed := d.observedReplicas.Load(); observed > 0 {
		replicas = int(observed)
		divide = true
	} else if d.config.expectedReplicas > 0 {
		replicas = d.config.expectedReplicas
		divide = true
	} else {
		replicas = 1
	}
	state := int64(-1)
	if divide {
		state = int64(replicas)
	}
	if d.appliedReplicas.Load() != state && d.appliedReplicas.Swap(state) != state {
		effective := d.config.maxConcurrency
		if divide {
			effective = d.requestShare(d.config.maxConcurrency, replicas)
			d.logger.Info("Dividing request capacity across EPP replicas", "replicas", replicas,
				"maxConcurrency", d.config.maxConcurrency, "effectiveMaxConcurrency", effective)
		}
		if d.config.dynamicBudget {
			metrics.RecordFlowControlRequestBudget(d.typedName.Name, effective, replicas)
		}
	}
	return replicas, divide
}

func (d *detector) logReplicaCountUnavailable(msg string) {
	if !d.replicaCountMissing.Load() && d.replicaCountMissing.CompareAndSwap(false, true) {
		d.logger.Info(msg+"; dynamicBudget keeps the full request limit and aggregate in-flight load until a count is known or expectedReplicas is set",
			"expectedReplicas", d.config.expectedReplicas)
	}
}

// requestShare returns this replica's share of an endpoint's request capacity. Shares round
// up so they never sum below the capacity, and are at least 1. An engine with a capacity of 0
// rejects every request, so its share is 0 too.
func (d *detector) requestShare(capacity int64, replicas int) int64 {
	if capacity == 0 {
		return 0
	}
	share := math.Ceil(float64(capacity) / float64(replicas) * d.config.budgetOversubscription)
	return max(int64(share), 1)
}

// resolveLocalLoadReader resolves and caches the in-flight load producer's
// LocalInFlightLoadReader once per detector.
func (d *detector) resolveLocalLoadReader() datalayer.LocalInFlightLoadReader {
	if d.handle == nil {
		return nil
	}
	if cached := d.localLoad.Load(); cached != nil {
		return cached.reader
	}
	r, ok := d.handle.Plugin(d.inFlightLoadProducerName).(datalayer.LocalInFlightLoadReader)
	if d.localLoad.CompareAndSwap(nil, &localLoadSource{reader: r}) && !ok {
		d.logger.Info("In-flight load producer does not report local load; dynamicBudget compares the "+
			"divided request capacity against the endpoint attribute, which may include peer load",
			"inFlightLoadProducer", d.inFlightLoadProducerName)
	}
	return r
}
