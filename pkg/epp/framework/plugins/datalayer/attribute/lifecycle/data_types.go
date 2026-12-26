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

package lifecycle

import (
	"bytes"
	"encoding/gob"
	"time"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	lifecycleconstants "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/endpointlifecycle/constants"
)

// EndpointLifecycleDataKey carries the per-endpoint lifecycle snapshot
// published by endpoint-lifecycle-producer through a DynamicAttribute.
var EndpointLifecycleDataKey = fwkplugin.NewDataKey("EndpointLifecycleDataKey", lifecycleconstants.EndpointLifecycleProducerType)

// State describes an endpoint's lifecycle phase for routing decisions.
type State string

const (
	StateJoining  State = "joining"
	StateActive   State = "active"
	StateDraining State = "draining"
	StateGone     State = "gone"
)

// EndpointLifecycle is a read-only value snapshot returned through a
// DynamicAttribute; Clone copies by value with zero nested allocations.
type EndpointLifecycle struct {
	// State is the current lifecycle phase (joining, active, draining, or gone).
	State State `json:"state"`
	// EnteredAt is when State began; it is zero when StateActive is synthesized
	// from cross-replica completion sums.
	EnteredAt time.Time `json:"enteredAt"`
	// Admissions counts requests admitted through the lifecycle producer's
	// PreRequest hook; summed across replicas when cross-replica sync is enabled.
	Admissions int64 `json:"admissions"`
	// Completions counts natural completions passing !Response.IsErrorResponse()
	// (HTTP 2xx or missing status with empty or "0" gRPC status); summed across
	// replicas when cross-replica sync is enabled.
	Completions int64 `json:"completions"`
	// InFlight counts active admitted streams for this endpoint (local replica
	// value; summed across replicas when cross-replica sync is enabled).
	InFlight int64 `json:"inFlight"`

	initialSync bool
}

type endpointLifecycleWire struct {
	State       State
	EnteredAt   time.Time
	Admissions  int64
	Completions int64
	InFlight    int64
	InitialSync bool
}

// IsInitialSync reports whether l represents a StateActive snapshot populated
// from an initial discovery snapshot rather than confirmed active state.
func (l *EndpointLifecycle) IsInitialSync() bool {
	return l != nil && l.initialSync && l.State == StateActive
}

// WithInitialSync returns a copy of l marked as originating from an initial
// discovery snapshot when l.State is StateActive.
func (l EndpointLifecycle) WithInitialSync() EndpointLifecycle {
	if l.State == StateActive {
		l.initialSync = true
	}
	return l
}

// GobEncode encodes all fields of l, including initial-sync provenance, so
// cross-replica syncers preserve initial-sync rank across the wire.
func (l EndpointLifecycle) GobEncode() ([]byte, error) {
	var buf bytes.Buffer
	err := gob.NewEncoder(&buf).Encode(endpointLifecycleWire{
		State:       l.State,
		EnteredAt:   l.EnteredAt,
		Admissions:  l.Admissions,
		Completions: l.Completions,
		InFlight:    l.InFlight,
		InitialSync: l.IsInitialSync(),
	})
	if err != nil {
		return nil, err
	}
	return buf.Bytes(), nil
}

// GobDecode decodes the wire representation produced by GobEncode into l.
func (l *EndpointLifecycle) GobDecode(data []byte) error {
	var wire endpointLifecycleWire
	if err := gob.NewDecoder(bytes.NewReader(data)).Decode(&wire); err != nil {
		return err
	}
	*l = EndpointLifecycle{
		State:       wire.State,
		EnteredAt:   wire.EnteredAt,
		Admissions:  wire.Admissions,
		Completions: wire.Completions,
		InFlight:    wire.InFlight,
		initialSync: wire.InitialSync && wire.State == StateActive,
	}
	return nil
}

// Clone returns an independent value copy of l, or nil when l is nil.
func (l *EndpointLifecycle) Clone() fwkdl.Cloneable {
	if l == nil {
		return nil
	}
	cp := *l
	return &cp
}
