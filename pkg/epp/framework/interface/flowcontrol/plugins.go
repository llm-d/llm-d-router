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

package flowcontrol

import (
	"context"
	"errors"
	"time"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
)

var (
	// ErrIncompatiblePriorityType indicates that a FairnessPolicy attempted to compare items from two different flow
	// queues whose ItemComparators have different ScoreType values, making a meaningful comparison impossible.
	ErrIncompatiblePriorityType = errors.New("incompatible priority score type for comparison")
)

// FairnessPolicy governs the distribution of dispatch opportunities among competing Flows within the same Priority
// Band.
//
// In simple terms, this policy answers the question: "Which flow gets to dispatch a request next?"
//
// While "Priority" determines strictly which group of flows is serviced first, "Fairness" determines how resources are
// shared when multiple flows in that same group are fighting for capacity.
//
// Architecture (Flyweight Pattern):
// Fairness plugins are Singletons. A single instance of a FairnessPolicy handles the logic for potentially many
// different Priority Bands. To support this, the plugin must be purely functional, separating its Logic (methods) from
// its State (data).
//
//   - Logic: Defined here in the FairnessPolicy interface.
//   - State: Created via NewState() and stored on the PriorityBandAccessor.
//
// Conformance: Implementations MUST ensure all methods are goroutine-safe.
type FairnessPolicy interface {
	plugin.Plugin

	// NewState creates the scoped, mutable storage required by this policy for a single Priority Band.
	//
	// Because the plugin instance itself is shared globally, it cannot hold state like "current round-robin index" or
	// "accumulated deficits" inside struct fields. Instead, it creates this state object once per Band.
	//
	// The Flow Registry manages the lifecycle of this object, storing it on the Priority Band and passing it back to the
	// plugin via the PriorityBandAccessor during Pick.
	//
	// Returns:
	//   - any: The opaque state object (e.g., &roundRobinCursor{index: 0}).
	NewState(ctx context.Context) any

	// Pick inspects the active flows in the provided Flow Group (Priority Band) and selects the "winner" for the next
	// dispatch attempt.
	//
	// This is the core logic loop. The implementation should:
	//  1. Retrieve its scoped state from band.GetPolicyState().
	//  2. Cast the state to its concrete type (e.g., *roundRobinCursor).
	//  3. Apply its algorithm to select a FlowQueueAccessor.
	//  4. Update the state (e.g., increment the cursor) if necessary.
	//
	// State may also be updated out-of-band (e.g., from monitoring a metrics server, from integrating with request
	// lifecycle hooks, etc.).
	//
	// Returns:
	//   - flow: The Flow to service next. Returns nil if no valid candidate is found (e.g., all queues empty).
	//   - err: Only returned for unrecoverable internal errors. Policies should generally return (nil, nil) if simply
	//     nothing is eligible.
	Pick(ctx context.Context, flowGroup PriorityBandAccessor) (flow FlowQueueAccessor, err error)
}

// OrderingPolicy governs the strict sequence of service within a single Flow.
//
// In simple terms, this policy answers the question: "Which request in this specific queue should be processed next?"
//
// While "Fairness" governs the competition between flows, "Ordering" dictates the internal discipline of a single
// flow. This allows different flows to have different internal service objectives (e.g., FCFS vs. EDF).
//
// Architecture (Flyweight Pattern):
// Ordering policies are Singletons. A single instance handles the logic for all queues in a Priority Band.
// The policy is purely functional.
//
//   - Logic: Defined here as a Comparator-centric interface.
//   - State: Ordering policies are generally stateless, operating on the intrinsic properties of the items.
//
// Conformance: Implementations MUST ensure all methods are goroutine-safe.
type OrderingPolicy interface {
	plugin.Plugin

	// Less reports whether item 'a' should be dispatched before item 'b'.
	// This makes the policy act as a sort.Interface for the queue, determining the dispatch order
	// (the queue's head is the highest-priority item per this comparator).
	//
	// Invariant: returning true means 'a' has higher priority than 'b'.
	Less(a, b QueueItemAccessor) bool
}

// SaturationDetector provides real-time load signals.
//
// Plugins implementing this interface provide a continuous saturation gradient [0.0, 1.0+] based on
// the observed state of the endpoints.
type SaturationDetector interface {
	plugin.Plugin

	// Saturation returns the aggregate saturation level of the candidate pool.
	//
	//   - A value >= 1.0 indicates that the system is fully saturated. Values strictly > 1.0
	//     represent the depth of overload, scaling proportionally with the excess load.
	//   - A value < 1.0 indicates the ratio of used capacity to total available capacity.
	//
	// The FlowController consumes this signal to make dispatch decisions:
	//   - If Saturation() >= 1.0: Stop dispatching and apply backpressure (buffer requests).
	//   - If Saturation() < 1.0: Continue dispatching traffic to the pool.
	//
	// The endpoints slice is owned by the framework: read-only, and it MUST NOT be retained after the
	// call returns.
	Saturation(ctx context.Context, endpoints []datalayer.Endpoint) float64
}

// CapacitySource names where a saturation detector resolved an endpoint's capacity from.
type CapacitySource string

const (
	// CapacitySourceOverride is capacity set by a matched endpointOverrides entry.
	CapacitySourceOverride CapacitySource = "override"
	// CapacitySourceEngine is capacity derived from the serving engine's own configuration.
	CapacitySourceEngine CapacitySource = "engine"
	// CapacitySourceConfig is capacity the operator explicitly configured at the pool level.
	CapacitySourceConfig CapacitySource = "config"
	// CapacitySourceDefault is the detector's built-in default, used when no override
	// matches, no capacity is explicitly configured, and the engine's configuration is
	// unknown.
	CapacitySourceDefault CapacitySource = "default"
)

// EndpointCapacityReporter is an optional interface for a SaturationDetector that can report
// the per-endpoint capacity it resolves. The FlowController exports the breakdown as the
// pool-level flow_control_pool_capacity_requests and flow_control_pool_capacity_tokens gauges,
// labeled by CapacitySource, and uses the request total for queue capacity limits left unset.
//
// Implementations MUST be goroutine-safe.
type EndpointCapacityReporter interface {
	// EndpointCapacity returns the sum of the resolved request and token capacity of the given
	// endpoints, bucketed by the source each limit resolved from. Every capacity source is
	// present in the returned maps, zero when no endpoint resolved from it. The returned maps
	// are owned by the caller.
	EndpointCapacity(endpoints []datalayer.Endpoint) (requests, tokens map[CapacitySource]int64)
}

// Pipeline stages named by WithSaturationStage.
const (
	SaturationStagePrefill = "prefill"
	SaturationStageDecode  = "decode"
)

type saturationStageKey struct{}

// WithSaturationStage returns a context naming the pipeline stage (SaturationStagePrefill or
// SaturationStageDecode) whose endpoints a SaturationDetector.Saturation call evaluates.
func WithSaturationStage(ctx context.Context, stage string) context.Context {
	return context.WithValue(ctx, saturationStageKey{}, stage)
}

// SaturationStageFromContext returns the stage set by WithSaturationStage, or "" when the
// endpoints were not partitioned by stage.
func SaturationStageFromContext(ctx context.Context) string {
	stage, _ := ctx.Value(saturationStageKey{}).(string)
	return stage
}

type withoutRunAheadKey struct{}

// WithoutRunAhead evaluates ordinary capacity, including outstanding stage holds.
func WithoutRunAhead(ctx context.Context) context.Context {
	return context.WithValue(ctx, withoutRunAheadKey{}, true)
}

// RunAheadExcluded reports whether saturation uses the unexpanded capacity.
func RunAheadExcluded(ctx context.Context) bool {
	return ctx.Value(withoutRunAheadKey{}) == true || StageHoldsExcluded(ctx)
}

type withoutStageHoldsKey struct{}

// WithoutStageHolds returns a context for which SaturationDetector.Saturation leaves out the holds
// and the run-ahead limit of a StageHoldTracker: load and dispatch reservations against the plain
// capacity. It answers whether a request that already holds the stage can start there now. A
// detector that counts no holds returns what it always returns.
func WithoutStageHolds(ctx context.Context) context.Context {
	return context.WithValue(ctx, withoutStageHoldsKey{}, true)
}

// StageHoldsExcluded reports whether the context comes from WithoutStageHolds.
func StageHoldsExcluded(ctx context.Context) bool {
	excluded, _ := ctx.Value(withoutStageHoldsKey{}).(bool)
	return excluded
}

// DispatchReservationTracker closes the observation gap between flow-control dispatch and the
// request lifecycle hooks that publish in-flight load. A reservation is created immediately
// before a request is released from the flow-control queue and removed after PreRequest hooks
// have published the request to the endpoint load signal.
//
// Reservations are pool-wide: scheduling chooses the destination after dispatch, so a reservation
// is not scoped to a stage or endpoint. An implementation that watches a subset of endpoints
// (for example a stage-scoped child of a composite detector) counts every outstanding
// reservation against its own capacity.
//
// Implementations MUST be goroutine-safe. Request IDs are the reservation identity; duplicate
// reserve and release calls must be idempotent.
type DispatchReservationTracker interface {
	ReserveDispatch(requestID string) bool
	ReleaseDispatch(requestID string) bool
}

// ReservationBoundedDetector is an optional interface for a SaturationDetector whose
// Saturation can be bounded by its local dispatch reservations.
//
// When ReservationsBoundSaturation returns true, the flow controller drains queued requests in
// bounded bursts per dispatch tick instead of one dispatch per tick. ReservationsBoundSaturation
// is queried once at processor initialization and must return a constant value for the detector's
// lifetime.
type ReservationBoundedDetector interface {
	DispatchReservationTracker

	// ReservationsBoundSaturation reports whether a reservation taken by ReserveDispatch is
	// reflected, before ReserveDispatch returns, in every signal Saturation reports.
	ReservationsBoundSaturation() bool
}

// StageHoldTracker is an optional interface for a SaturationDetector that can count an admitted
// request against one stage before an endpoint of that stage has load for it. A gate that admits a
// disaggregated request once, at its first worker call, holds the decode stage until the decode
// call starts. A call to an endpoint that serves both stages is load on both, so the gate holds
// decode only while no decode endpoint has load for the request.
//
// Unlike a dispatch reservation, a hold counts on its own stage only. requestID is the ID the
// request was dispatched under: on the held stage, a request with a dispatch reservation and a hold
// counts once. Taking the hold before ReleaseDispatch therefore narrows the reservation to the held
// stage without moving that stage's count.
//
// A hold has no timeout. The caller releases it on every path that ends the request.
//
// The decode call of a request that holds decode must not wait for that hold. A caller that makes
// such a call wait for room reads Saturation with WithoutStageHolds.
//
// Implementations MUST be goroutine-safe.
type StageHoldTracker interface {
	DispatchReservationTracker

	// SetRunAheadLimit lets the load and the holds of a stage exceed its capacity by limit requests:
	// Saturation reaches 1.0 for the stage at capacity plus limit. It returns an error when
	// Saturation does not count holds on the stage. A gate that relies on holds must then not
	// start, whatever its limit. It is called at most once for a stage, before the first Saturation
	// call.
	SetRunAheadLimit(stage string, limit int64) error

	// AcquireHold counts the request against the stage in every Saturation call that starts after it
	// returns. It returns false, and changes nothing, when the request already holds the stage.
	AcquireHold(requestID, stage string) bool

	// ReleaseHold ends a hold. It returns false, and changes nothing, when the request does not hold
	// the stage, so releasing twice is safe. A released stage can be acquired again.
	ReleaseHold(requestID, stage string) bool

	// WithLoadTransition runs fn while no Saturation call on this detector is in progress. A caller
	// that publishes a request's endpoint load and releases its hold in one fn keeps Saturation from
	// counting the request twice or not at all. fn must not block, and must not call Saturation or
	// WithLoadTransition.
	WithLoadTransition(fn func())
}

type continuationKey struct{}

// WithAdmittedDecodeContinuation marks a decode leg covered by an admission hold.
func WithAdmittedDecodeContinuation(ctx context.Context) context.Context {
	return context.WithValue(ctx, continuationKey{}, true)
}

// IsAdmittedDecodeContinuation reports whether the decode leg can use held capacity.
func IsAdmittedDecodeContinuation(ctx context.Context) bool {
	return ctx.Value(continuationKey{}) == true
}

// RequiredStagesDetector is an optional interface for a SaturationDetector configured with the
// stages the pool cannot serve requests without.
//
// The flow controller skips a stage that has no endpoints, because a pool that is not split by
// role has an empty prefill stage. While a stage returned by RequiredStages has no endpoints and
// the pool has others, the flow controller treats the pool as it treats an empty pool: dispatch is
// gated and queued requests wait on the no-endpoint budget. RequiredStages is queried once at
// processor initialization.
type RequiredStagesDetector interface {
	// RequiredStages returns the required stages, each SaturationStagePrefill or
	// SaturationStageDecode.
	RequiredStages() []string
}

// MetricsStalenessReporter is an optional interface for a SaturationDetector that treats endpoint
// metrics older than a threshold as stale.
//
// The wait between a confirmed eviction and the next eviction decision covers the reported
// threshold, to give Saturation time to reflect the freed capacity. A metrics source with a longer
// scrape interval can still be stale when the wait ends. The threshold is read at startup, so it
// must not change afterwards.
type MetricsStalenessReporter interface {
	// MetricsStalenessThreshold returns how old an endpoint's metrics can be before the detector
	// treats them as stale, or zero when no threshold is known.
	MetricsStalenessThreshold() time.Duration
}

// UsageLimitPolicy computes the usage limit of a priority band dynamically.
//
// The goal of this policy is to enable adaptive capacity management by gating lower-priority traffic
// as the pool approaches saturation, reserving headroom for future higher-priority requests.
//
// Saturation represents resource usage as a fraction of total capacity (0.0 = idle, 1.0 = fully saturated)
// as described in [/pkg/epp/flowcontrol/contracts.SaturationDetector]
//
// Architecture (Mostly Stateless Singleton):
// UsageLimitPolicy plugins are Singletons. A single instance handles limit computation for all priority bands.
// The plugin SHOULD be stateless -- a pure function mapping the current saturation and active priority
// domain to a set of ceilings. Small bounded dispatch-spreading state (e.g. a tick counter used to fold
// successive calls into a proportional duty cycle) is permitted; signal conditioning (trend detection,
// smoothing) is not, and belongs in the SaturationDetector layer.
//
// Integration:
// This policy is called during dispatch decision-making, before a request is allowed to proceed. Each band's
// ceiling is authoritative for that band alone: if saturation is at or above the ceiling computed for a
// priority, requests at that priority are gated (not dispatched). Gating is decided per band, independent of
// the order in which bands are visited and of the outcome at any other band.
//
// The framework calls ComputeLimit exactly once per dispatch cycle. This is a contract term, not an
// implementation detail: dispatch-spreading policies use the call itself as their time base (one tick
// per cycle), and computing all ceilings in one call is what lets every gated band observe the same
// open/closed decision within a cycle. The batch shape exists to preserve both properties.
//
// Conformance: Implementations MUST ensure all methods are goroutine-safe. Computed ceilings MUST be
// monotonically non-increasing in the given priority order (highest priority first). Monotonicity makes the
// open bands a prefix of that order, so every band that may dispatch outranks every gated band. Ceilings that
// rise as priority descends invert that: a lower band dispatches while a higher band is held back.
type UsageLimitPolicy interface {
	plugin.Plugin

	// ComputeLimit calculates usage ceilings for all currently active priority levels based on current
	// saturation, writing the ceiling for the n-th priority into the n-th element of the
	// caller-provided ceilings buffer. The plugin observes the active priority domain (which changes
	// dynamically as workloads come and go) and computes relative ceilings from scratch on each call.
	//
	// The framework guarantees len(ceilings) == len(priorities) and pre-fills every element with 1.0
	// (no gating), so an entry the plugin does not write fails open. Writing into the framework-owned
	// buffer means a result of the wrong size cannot exist; there is no return value to validate.
	//
	// Parameters:
	//   - ctx: Request context for logging, tracing, etc.
	//   - saturation: Current pool-wide resource saturation as a fraction [0.0, 1.0]
	//   - priorities: Ordered list of currently active priority levels (highest first).
	//     The slice is a shared snapshot owned by the framework: read-only, and it MUST NOT be
	//     retained after the call returns.
	//   - ceilings: Output buffer owned by the framework, valid only for the duration of the call.
	//     Ceiling semantics per element:
	//     - 0.0 = fully gated (cannot dispatch regardless of current saturation)
	//     - 1.0 = no gating (can dispatch until fully saturated)
	//     - Values between 0.0 and 1.0 reserve capacity headroom
	ComputeLimit(ctx context.Context, saturation float64, priorities []int, ceilings []float64)
}

// PeerDemand reports the requests queued per priority band on the other EPP replicas of the pool.
//
// Conformance: Implementations MUST be goroutine-safe and MUST NOT block: QueuedRequests is called from the
// dispatch cycle.
type PeerDemand interface {
	// QueuedRequests returns the requests queued in the priority band across peer replicas. ok is false when no
	// current view of the peers exists, in which case the caller acts on local state alone.
	QueuedRequests(priority int) (queued uint64, ok bool)
	// DispatchingRequests returns the requests peer replicas released from their queues, in any band, that are not
	// on an endpoint yet. ok is false when no current view of the peers exists.
	DispatchingRequests() (dispatching uint64, ok bool)
	// SyncInterval returns how often the view is refreshed from the peers.
	SyncInterval() time.Duration
}

// PeerDemandConsumer is an optional interface for a UsageLimitPolicy or SaturationDetector that reads
// PeerDemand. When flowControl.crossReplica publishes band demand, the FlowController calls SetPeerDemand once,
// before the first dispatch cycle.
type PeerDemandConsumer interface {
	SetPeerDemand(PeerDemand)
}

// BandSelectionParameters carries the inputs of a single Rank call.
//
// Every field is owned by the framework and valid only for the duration of the call: implementations MUST NOT
// modify or retain them.
type BandSelectionParameters struct {
	// Saturation is the current pool-wide resource saturation as a fraction [0.0, 1.0].
	Saturation float64

	// Priorities lists the currently active priority levels, highest first.
	Priorities []int

	// Ceilings holds the ceilings computed by the UsageLimitPolicy for this cycle, indexed in step with
	// Priorities. A band whose ceiling is at or below Saturation is gated and is skipped wherever it is
	// ranked.
	Ceilings []float64
}

// BandSelectionPolicy governs the order in which priority bands are offered a dispatch opportunity.
//
// In simple terms, this policy answers the question: "Which priority band gets to dispatch next?"
//
// While FairnessPolicy shares dispatch opportunities among the flows inside one band, band selection decides
// which bands compete and in what sequence. Strict order serves bands from highest to lowest priority, which
// lets a band starve while any higher band has work. Alternative implementations spread opportunities across
// bands to bound that starvation.
//
// Architecture (Stateful Singleton):
// A single instance serves the whole dispatch loop. Both methods are called only from the processor's dispatch
// goroutine, so scheduling state (round credits, virtual time) can live in plugin fields without
// synchronization.
//
// Conformance: state exposed outside the dispatch goroutine, such as metrics or introspection endpoints, MUST
// be goroutine-safe.
type BandSelectionPolicy interface {
	plugin.Plugin

	// Rank writes the sequence in which bands should be offered a dispatch opportunity, as indices into
	// params.Priorities, into the caller-provided order buffer.
	//
	// The framework walks that sequence and dispatches from the first band that yields an item, so a band
	// that is gated, empty, or fails to dispatch costs only its position in the sequence. Implementations
	// rank candidates without modelling queue occupancy or dispatch failure.
	//
	// The framework guarantees len(order) == len(params.Priorities) and pre-fills it with the identity
	// permutation, which is strict highest-to-lowest order, so a policy that writes nothing falls back to
	// strict dispatch. Writing into the framework-owned buffer means a result of the wrong size cannot
	// exist; there is no return value to validate. An order that omits or repeats an index is a programming
	// error: an omitted band never dispatches, and a repeated one is retried in place.
	//
	// Parameters:
	//   - ctx: Request context for logging, tracing, etc.
	//   - params: Inputs for this cycle.
	//   - order: Output buffer owned by the framework, valid only for the duration of the call.
	Rank(ctx context.Context, params BandSelectionParameters, order []int)

	// RecordDispatch reports the priority of the band that dispatched an item. The framework calls it at
	// most once per dispatch cycle, after the dispatch succeeds, and not at all on cycles that dispatch
	// nothing.
	//
	// Settling share accounting here ties it to the service a band actually received. A band charged at
	// ranking time for an item it never dispatched drifts away from its configured share.
	RecordDispatch(ctx context.Context, priority int)
}
