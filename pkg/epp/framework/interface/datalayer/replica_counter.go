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
// the store still holds a value it published within the syncer's state TTL and
// it has not published a draining marker. Consumers use the count to divide a
// deployment-wide limit across replicas.
type ReplicaCounter interface {
	// ActiveReplicas returns the number of live replicas, this one included,
	// and whether a count has been observed. It does not access the store.
	// After the store becomes unreachable it keeps returning the last observed
	// count. ok is false until the first successful publication. A peer that
	// has published a draining marker is not counted.
	ActiveReplicas() (count int, ok bool)
}

// Drainer is an optional interface for a plugin that changes behavior once the
// replica starts draining on SIGTERM. The replica keeps serving its in-flight
// requests but takes no new ones, so a syncer stops reporting it as live to
// peers.
type Drainer interface {
	StartDrain()
}
