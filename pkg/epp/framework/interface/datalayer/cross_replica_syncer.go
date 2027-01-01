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

import (
	"context"
	"errors"
	"time"

	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
)

// StateKey namespaces cross-EPP shared state.
type StateKey string

// CrossReplicaSyncer synchronizes shared state across EPP replicas.
// Implementations own the storage mechanism and must provide the atomic
// consistency required by GetOrSet. Get can run concurrently with Set and Delete.
type CrossReplicaSyncer interface {
	fwkplugin.Plugin

	// Set publishes the live local value for endpointID and refreshes the peer
	// aggregate used by Get. endpointID identifies one value within spec.StateKey;
	// it is usually an endpoint's namespaced name, but callers whose state is not
	// tied to an endpoint, such as flow control priority bands, pass their own ID.
	Set(ctx context.Context, spec CrossReplicaSpec, endpointID string) error

	// Get reads the live local value for endpointID and combines it with the
	// prepared peer aggregate. With OwnershipSingleOwner, ok is false and the
	// value nil when neither this replica nor a peer holds a value.
	Get(ctx context.Context, spec CrossReplicaSpec, endpointID string) (value any, ok bool, err error)

	// Delete removes this replica's value for endpointID.
	Delete(ctx context.Context, key StateKey, endpointID string) error

	// GetOrSet atomically returns the value already stored for key and id, or
	// stores candidate and returns it. This is global request-level state shared
	// across EPP replicas, not per-endpoint state. Use it only when exact
	// coordination is required. Implementations own a fixed expiration period.
	// The bool reports whether the returned value already existed. Implementations
	// must provide linearizable behavior across every EPP replica sharing the syncer.
	GetOrSet(ctx context.Context, key StateKey, id string, candidate any) (actual any, existed bool, err error)
}

// CrossReplicaStarter is an optional interface for a CrossReplicaSyncer that
// must start serving, for example open a listener, before it is used. The data
// layer calls Start once when cross-replica sync starts, and not when a
// configuration is only validated. ctx bounds the start itself. An error stops
// the EPP from starting.
type CrossReplicaStarter interface {
	Start(ctx context.Context) error
}

// CrossReplicaCloser lets a syncer notify peers after requests drain and
// before the serving context ends.
type CrossReplicaCloser interface {
	CrossReplicaSyncer

	// Close must be idempotent and safe for concurrent calls. It must tolerate
	// an unstarted syncer and active publishers, and return when ctx expires.
	Close(ctx context.Context)
}

// ErrCoordinationUnsupported is returned by GetOrSet from a CrossReplicaSyncer
// that cannot provide linearizable request-level state across replicas.
var ErrCoordinationUnsupported = errors.New("the cross-replica syncer does not support GetOrSet")

// CoordinationChecker is an optional interface for a CrossReplicaSyncer whose
// GetOrSet fails on every call. CheckCoordination returns that error, which
// wraps ErrCoordinationUnsupported, or nil when GetOrSet is supported.
type CoordinationChecker interface {
	CheckCoordination() error
}

// CoordinationConsumer is an optional interface for a plugin that calls
// GetOrSet on the configured CrossReplicaSyncer. Configuration fails when
// RequiresCoordination returns true and the syncer's CheckCoordination returns
// an error.
type CoordinationConsumer interface {
	RequiresCoordination() bool
}

// PartialPublishError is a SetBatch failure for an endpoint whose value reached
// some peers and not others. The failure counts as a publish error, and the
// runtime still imports the endpoint's peer snapshot.
type PartialPublishError struct{ Err error }

func (e *PartialPublishError) Error() string { return e.Err.Error() }

func (e *PartialPublishError) Unwrap() error { return e.Err }

// CrossReplicaBatchSyncer is an optional interface for a CrossReplicaSyncer
// that publishes many endpoints in one call. When the syncer implements it,
// the data layer publisher calls SetBatch once per contributor per cycle in
// place of Set. It does not hold its endpoint lock during the call; endpoints
// removed while it runs are deleted afterwards. The flow control publisher
// calls SetBatch once per cycle with every priority band and never deletes:
// a removed band's last value, which is zero, expires after the syncer's state TTL.
type CrossReplicaBatchSyncer interface {
	// SetBatch publishes the live local value for each endpoint in endpointIDs
	// and refreshes the peer aggregates used by Get. timeout is positive and
	// bounds each unit of work the implementation sends, such as one
	// transaction. It returns an error for each endpoint that was not
	// published, including endpoints left unattempted when ctx ends, and must
	// return promptly when ctx ends. A nil
	// or empty map means every endpoint was published. Calls for different specs
	// can run concurrently with the same endpointIDs, so implementations must
	// not modify it.
	SetBatch(ctx context.Context, spec CrossReplicaSpec, endpointIDs []string, timeout time.Duration) map[string]error
}

// CrossReplicaPeerReader is optionally implemented by a CrossReplicaSyncer.
// PeerSnapshot returns the peer-only aggregate the syncer holds for endpointID
// and a version of the peer state the syncer saw when it built that aggregate.
// The version changes whenever the peer values or the set of peers behind the
// aggregate change, and can also change while the aggregate stays the same.
// How far a snapshot can lag the peers is up to the syncer. A snapshot with
// no peers is spec.Aggregate(nil) and has a version too. Versions are only
// compared for equality; one can repeat an earlier value when the peer state
// returns to it. ok is false when the syncer holds no snapshot for
// endpointID, which is not the same as a snapshot with no peers. The returned
// value is shared and must not be modified. PeerSnapshot does not call the
// store or peers itself and can run concurrently with Set, SetBatch and
// Delete.
type CrossReplicaPeerReader interface {
	PeerSnapshot(spec CrossReplicaSpec, endpointID string) (peer any, version uint64, ok bool)
}

// EncodedValue is an optional interface for a Read value that keeps its own
// encoding. A syncer publishes these bytes instead of encoding the value on every
// Set, and peers tell from them whether the value changed.
type EncodedValue interface {
	Cloneable
	// Encoded returns a gob stream that decodes into the value's type. Callers
	// keep the bytes, so neither side modifies them.
	Encoded() ([]byte, error)
}

// MaxSequencedElementBytes is the largest encoded element payload a sequenced
// value publishes, excluding transport framing added by a syncer. A larger
// element is a retraction of its own generation.
const MaxSequencedElementBytes = 1 << 20

// SequencedValue is an optional interface for a Read value made of elements at
// consecutive generations, appended at the newest end and dropped from the
// oldest end. A generation is not reused for different content while the
// value's generations keep increasing. An element bigger than
// MaxSequencedElementBytes is a retraction of that generation. A syncer can
// replicate such a value by sending only the elements it has not sent before.
//
// In NewSequence and Advance, each encoded element consumes one generation,
// even if its payload is empty. An empty list adds no generations. Both
// methods return an error if the exclusive tip would overflow uint64.
//
// A syncer can count all payload bytes in a suffix before it applies
// retractions. If a later element in the same suffix retracts an earlier
// one, the producer keeps the earlier slot but clears its payload before
// publication.
//
// Methods do not modify the receiver. A producer does not modify a returned
// value or its backing slices after Read returns it, so a syncer can retain and
// read it from concurrent goroutines. Without an intervening Delete, a producer
// that discards and recreates an endpoint sequence starts above every
// generation it published for that endpoint.
type SequencedValue interface {
	Cloneable
	// SequenceBase is the generation of the oldest element.
	SequenceBase() uint64
	// SequenceTip is one past the generation of the newest element.
	SequenceTip() uint64
	// ElementSize is the encoded size in bytes of the element at gen. Callers
	// must pass SequenceBase() <= gen < SequenceTip(). The returned size equals
	// the number of bytes AppendElement appends and is at most
	// MaxSequencedElementBytes.
	ElementSize(gen uint64) int
	// AppendElement appends the encoding of the element at gen to dst. Callers
	// must pass SequenceBase() <= gen < SequenceTip().
	AppendElement(dst []byte, gen uint64) []byte
	// Advance returns a value holding the receiver's elements at or above base
	// followed by elems. The encoded elements start at max(base, SequenceTip()).
	// The exclusive tip is max(base, SequenceTip()) + uint64(len(elems)).
	Advance(base uint64, elems [][]byte) (SequencedValue, error)
	// NewSequence returns a value of the receiver's type holding elems, the
	// encoded elements starting at generation base. Its exclusive tip is
	// base + uint64(len(elems)).
	NewSequence(base uint64, elems [][]byte) (SequencedValue, error)
}

// CrossReplicaContributor is an opt-in interface for endpoint extractors that
// want their installed attributes to reflect cross-replica aggregate state.
// The plugin's Extract method is unchanged; the runtime detects this interface
// and wires the syncer transparently. Prefer it for per-endpoint state that can
// tolerate periodic synchronization.
type CrossReplicaContributor interface {
	CrossReplicaState() CrossReplicaSpec
}

// CrossReplicaImporter is optionally implemented by a CrossReplicaContributor
// to fold peer state into local state off the request path. When the syncer
// implements CrossReplicaPeerReader, the runtime calls it only when the peer
// version for endpointID changed, never on the request path, and never
// concurrently for the same (contributor, endpointID). peer is read-only and
// shared with the syncer. An empty peer value means no peer currently
// publishes for endpointID. ctx is canceled when the endpoint is deleted; once
// ctx is done the importer must return promptly. The runtime dispatches
// EventDelete for endpointID only after the call has returned. Must be
// idempotent. A returned error makes the runtime retry the same peer value.
type CrossReplicaImporter interface {
	ImportCrossReplica(ctx context.Context, endpointID string, peer any) error
}

// Ownership says which replicas hold a value for an endpoint.
type Ownership int

const (
	// OwnershipPerReplica is the default: every replica publishes its own value
	// for every endpoint, and Aggregate combines them.
	OwnershipPerReplica Ownership = iota
	// OwnershipSingleOwner is for state that one replica holds per endpoint,
	// such as the metrics of an endpoint only that replica scrapes. Read returns
	// nil for an endpoint this replica holds no value for. Set and SetBatch then
	// publish nothing for it, remove the value this replica published before, and
	// still keep the peers' values, from the first call on. Aggregate picks one
	// value when two replicas hold one, as while an endpoint changes owner.
	OwnershipSingleOwner
)

// CrossReplicaSpec declares what a CrossReplicaContributor publishes and where.
type CrossReplicaSpec struct {
	// StateKey namespaces this contributor's data in the syncer.
	StateKey StateKey

	// AttributeKey is the attribute map key the plugin installs in Extract.
	// The runtime overwrites this key with a syncer-reading closure. Zero
	// installs none, for a CrossReplicaImporter that writes the endpoint itself.
	AttributeKey fwkplugin.DataKey

	// Ownership is OwnershipPerReplica unless set.
	Ownership Ownership

	// Read returns the live local value for the given endpoint. It returns nil
	// only with OwnershipSingleOwner.
	Read func(endpointID string) Cloneable

	// Aggregate combines per-replica values into a single aggregate. Its output
	// must have the same type and may be passed back as an input when Get combines
	// the cached peer aggregate with the live local value. It must accept no
	// values and return an empty aggregate of the same type.
	Aggregate func(values []any) any

	// MarkHeld, when set, returns a marked copy of a peer aggregate of the same
	// type. A syncer that keeps an aggregate past its TTL because it cannot
	// refresh it calls MarkHeld before Get combines it, not in PeerSnapshot.
	MarkHeld func(peer any) any

	// SyncDisabled opts this contributor out of cross-replica synchronization
	// even though it implements CrossReplicaContributor. When true, the runtime
	// neither publishes the plugin's state nor installs the aggregate-reading
	// attribute, so the plugin's local value is used as-is. The zero value
	// (false) keeps synchronization enabled.
	SyncDisabled bool

	// StateTTL asks the syncer to keep this replica's published value for at
	// least this long after its last successful Set or SetBatch. A syncer
	// that supports it uses the larger of StateTTL and its own configured
	// TTL; a syncer may ignore it. Zero keeps the syncer's TTL.
	StateTTL time.Duration
}
