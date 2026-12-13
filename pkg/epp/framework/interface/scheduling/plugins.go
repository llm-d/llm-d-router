/*
Copyright 2025 The Kubernetes Authors.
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

package scheduling

import (
	"context"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
)

// ScorerCategory marks the preference a scorer applies when scoring candidate endpoints.
type ScorerCategory string

const (
	// Affinity indicates a scorer that prefers endpoints with existing locality, such as kv-cache or session-related state,
	// and therefore tends to give higher scores to the same endpoints.
	Affinity ScorerCategory = "Affinity"

	// Distribution indicates a scorer that prefers spreading requests evenly across all candidate endpoints to avoid
	// hotspots and improve overall utilization.
	Distribution ScorerCategory = "Distribution"

	// Balance indicates a scorer that its preference is balanced between Affinity and Distribution.
	Balance ScorerCategory = "Balance"
)

// ProfileHandler defines the extension points for handling multi SchedulerProfile instances.
// More specifically, this interface defines the 'Pick' and 'ProcessResults' extension points.
type ProfileHandler interface {
	plugin.Plugin
	// Pick selects the SchedulingProfiles to run from a list of candidate profiles, while taking into consideration the request properties
	// and the previously executed SchedluderProfile cycles along with their results.
	Pick(ctx context.Context, request *InferenceRequest, profiles map[string]SchedulerProfile,
		profileResults map[string]*ProfileRunResult) map[string]SchedulerProfile

	// ProcessResults handles the outcome of the profile runs after all profiles ran.
	// It may aggregate results, log test profile outputs, or apply custom logic. It specifies in the SchedulingResult the
	// key of the primary profile that should be used to get the request selected destination.
	// When a profile run fails, its result in the profileResults map is nil.
	ProcessResults(ctx context.Context, request *InferenceRequest,
		profileResults map[string]*ProfileRunResult) (*SchedulingResult, error)
}

// Filter defines the interface for filtering a list of pods based on context.
// Do not retain the pods slice or its Endpoint elements after Filter returns.
// The framework may reuse them across invocations.
type Filter interface {
	plugin.Plugin
	Filter(ctx context.Context, request *InferenceRequest, pods []Endpoint) []Endpoint
}

// Scorer defines the interface for scoring a list of pods based on context.
// Scorers must score pods with a value within the range of [0,1] where 1 is the highest score.
// If a scorer returns value greater than 1, it will be treated as score 1.
// If a scorer returns value lower than 0, it will be treated as score 0.
// Do not retain the pods slice or its Endpoint elements after Score returns.
// The framework may reuse them across invocations.
type Scorer interface {
	plugin.Plugin
	Category() ScorerCategory
	Score(ctx context.Context, request *InferenceRequest, pods []Endpoint) map[Endpoint]float64
}

// PickTimeScorer is an optional Scorer extension for scorers whose input is
// in-flight load that changes as concurrent requests are scheduled, such as
// the load reported by inflight-load-producer, which includes pick-time
// reservations.
//
// Requests are scheduled concurrently. A scorer that runs with the other
// scorers reads the load as it was when the request started scoring, and
// endpoints picked by concurrent requests in the meantime are invisible to
// it, so a burst converges on the same endpoint. When ScoreAtPick returns
// true, the scheduler profile instead runs the scorer at pick time, inside a
// critical section that also covers the picker and the reservation of the
// picked endpoint. Every request is then scored against all picks reserved
// before it, which places a concurrent burst exactly as if its requests had
// been scheduled one at a time.
//
// Only cheap scorers should opt in, since they run while the critical
// section is held. Of the in-tree scorers that read in-flight load,
// token-load-scorer and active-request-scorer implement this;
// latency-observation-scorer also reads in-flight load but deliberately
// does not (its scoring cost is not justified under the pick mutex).
//
// Scope of the guarantee: the one-at-a-time placement holds within a
// single EPP replica, where the pick mutex enforces it. Across replicas
// there is no shared mutex; each replica sees the others' reservations
// only through the cross-replica syncer, so cross-replica placement is
// only as fresh as the syncer interval. A burst split across replicas
// can therefore still converge on the same endpoint for one sync
// interval.
type PickTimeScorer interface {
	Scorer
	// ScoreAtPick reports whether the scorer runs at pick time.
	ScoreAtPick() bool
}

// Picker picks the final pod(s) to send the request to.
// Do not retain the scoredPods slice or its Endpoint elements after Pick
// returns, except in the returned ProfileRunResult. The framework may reuse
// them across invocations.
type Picker interface {
	plugin.Plugin
	Pick(ctx context.Context, scoredPods []*ScoredEndpoint) *ProfileRunResult
}

// EndpointReserver is implemented by data producers that track per-endpoint
// in-flight load. The scheduler calls ReserveProfileResult immediately after
// a profile's picker has selected an endpoint, so that concurrently-scheduled
// requests observe each pick instead of waiting for the post-dispatch
// (PreRequest) accounting to land. Without reservations, a burst of requests
// scheduled in parallel is scored against the same pre-pick snapshot and
// converges on the same endpoint (the thundering herd).
//
// Reservations are request-scoped: each is converted into the real in-flight
// counters when the request is dispatched (PreRequest) and released through
// the request-handling RequestAbandoned hook when the request is not
// forwarded, with the staleness janitor as a fallback.
type EndpointReserver interface {
	// ReserveProfileResult reserves the primary target of profileName's run
	// result on behalf of the request identified by requestID. ctx must be
	// the request's lifetime context so the reservation is reclaimed if the
	// request never dispatches.
	ReserveProfileResult(ctx context.Context, requestID, profileName string, result *ProfileRunResult)
}
