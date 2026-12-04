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

package datalayer

// ReplicaCounter is an optional interface for a CrossReplicaSyncer that can
// count the EPP replicas currently sharing state. A replica counts as live while
// the store still holds a value it published within the syncer's state TTL.
// Consumers use the count to divide a deployment-wide limit across replicas.
type ReplicaCounter interface {
	// ActiveReplicas returns the number of live replicas, this one included,
	// and whether a count has been observed. It does not access the store.
	// After the store becomes unreachable it keeps returning the last observed
	// count. ok is false until the first successful publication.
	ActiveReplicas() (count int, ok bool)
}

// LocalInFlightLoadReader is an optional interface for a plugin that reports
// this replica's own in-flight load for one endpoint, excluding load published
// by other replicas. A limit divided across replicas is compared against this
// value: a CrossReplicaContributor's installed attribute can hold the aggregate
// across replicas, which would count peer load against this replica's share.
type LocalInFlightLoadReader interface {
	// LocalInFlightLoad returns this replica's in-flight requests and tokens for
	// endpointID, which is EndpointMetadata.ID.String().
	LocalInFlightLoad(endpointID string) (requests, tokens int64)
}
