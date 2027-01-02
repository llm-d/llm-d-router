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

// Package loadsnapshot defines the engine-agnostic endpoint attribute contract
// for low-latency pushed engine load snapshots (such as SGLang's ZMQ PUB
// LoadStat stream).
package loadsnapshot

import (
	"time"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
)

// LoadSnapshotSourceType is the plugin type name for load-snapshot-source.
const LoadSnapshotSourceType = "load-snapshot-source"

// LoadSnapshotDataKey identifies the pushed LoadSnapshot attribute attached to
// an endpoint by load-snapshot-source.
var LoadSnapshotDataKey = fwkplugin.NewDataKey("LoadSnapshotDataKey", LoadSnapshotSourceType)

// FieldMask indicates which fields of a LoadSnapshot were explicitly populated
// by the reporting engine, distinguishing an unreported field from a reported
// zero value.
type FieldMask uint32

const (
	FieldRunningReqs FieldMask = 1 << iota
	FieldWaitingReqs
	FieldKVUsedTokens
	FieldKVMaxTokens
	FieldKVCacheUsage
	FieldDPRank
	FieldWaitingUncachedTokens
	FieldTotalTokens
	FieldMaxRunningReqs
	FieldTotalPrefillUncachedTokens
	FieldTotalPrefillBusyMicros
	FieldWaitingPrefetchTokens
	FieldTotalPrefetchTokens
	FieldTotalPrefetchBusyMicros
	FieldTotalPrefillSteps
	FieldTotalDecodeSteps
	FieldTotalDecodeBusyMicros
	FieldTotalPrefetchReqs
)

// LoadSnapshot holds a point-in-time engine load frame received from a push
// stream. Instances are treated as immutable after publication; all fields are
// value types so Clone is a shallow value copy.
type LoadSnapshot struct {
	// ObservedAt is the strictly monotonic local router timestamp when this
	// frame was received.
	ObservedAt time.Time
	// StalenessTTL is the freshness lease configured on the source.
	StalenessTTL time.Duration
	// Sequence is the wire sequence number reported by the publisher.
	Sequence uint64
	// Present records which fields were populated in this frame.
	Present FieldMask

	RunningReqs int64
	WaitingReqs int64
	// KVUsedTokens and KVMaxTokens are device KV-cache token occupancy and
	// capacity as reported by the engine (KVMaxTokens is 0 when unknown).
	KVUsedTokens int64
	KVMaxTokens  int64
	// KVCacheUsage is KVUsedTokens / KVMaxTokens clamped to [0, 1] when
	// KVMaxTokens > 0.
	KVCacheUsage float64
	// DPRank is the engine-reported data-parallel rank when present.
	DPRank int

	// Prefill backlog and capacity limits.
	WaitingUncachedTokens int64
	TotalTokens           int64
	MaxRunningReqs        int64

	// Monotonic cumulative prefill compute counters.
	TotalPrefillUncachedTokens int64
	TotalPrefillBusyMicros     int64
	TotalPrefillSteps          int64

	// External cache prefetch counters.
	WaitingPrefetchTokens   int64
	TotalPrefetchTokens     int64
	TotalPrefetchBusyMicros int64
	TotalPrefetchReqs       int64

	// Monotonic cumulative decode step counters.
	TotalDecodeSteps      int64
	TotalDecodeBusyMicros int64
}

// Has reports whether every bit in mask is set on s.
func (s *LoadSnapshot) Has(mask FieldMask) bool {
	return s != nil && s.Present&mask == mask
}

// FreshAt reports whether s was observed within its own StalenessTTL of now.
func (s *LoadSnapshot) FreshAt(now time.Time) bool {
	if s == nil {
		return false
	}
	return s.FreshWithin(now, s.StalenessTTL)
}

// FreshWithin reports whether s carries a non-zero ObservedAt timestamp within
// maxAge of now.
func (s *LoadSnapshot) FreshWithin(now time.Time, maxAge time.Duration) bool {
	if s == nil || s.ObservedAt.IsZero() || maxAge <= 0 {
		return false
	}
	age := now.Sub(s.ObservedAt)
	return age <= maxAge
}

// Clone implements fwkdl.Cloneable.
func (s *LoadSnapshot) Clone() fwkdl.Cloneable {
	if s == nil {
		return nil
	}
	cp := *s
	return &cp
}

// Peek reads the LoadSnapshot stored under key on ep without cloning when ep
// supports Peek, falling back to Get otherwise. Callers must not mutate the
// returned snapshot.
func Peek(ep fwksched.Endpoint, key fwkplugin.DataKey) (*LoadSnapshot, bool) {
	if ep == nil {
		return nil, false
	}
	if se, ok := ep.(*fwksched.ScoredEndpoint); ok && se != nil && se.Endpoint != nil {
		ep = se.Endpoint
	}
	type peeker interface {
		Peek(fwkplugin.DataKey) (fwkdl.Cloneable, bool)
	}
	var raw fwkdl.Cloneable
	var ok bool
	if pk, hasPeek := ep.(peeker); hasPeek {
		raw, ok = pk.Peek(key)
	} else {
		raw, ok = ep.Get(key)
	}
	if !ok || raw == nil {
		return nil, false
	}
	snap, ok := raw.(*LoadSnapshot)
	return snap, ok && snap != nil
}
