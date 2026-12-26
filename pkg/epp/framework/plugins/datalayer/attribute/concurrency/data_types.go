/*
Copyright 2026 The Kubernetes Authors.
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
	"time"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	inflightloadconstants "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/inflightload/constants"
)

// InFlightLoadDataKey carries the per-endpoint in-flight load snapshot used by
// load-aware scorers. Populated by InFlightLoadProducer.Produce on each
// candidate endpoint at the start of every scheduling cycle.
//
// Represents the live, real-time load on the endpoint (tokens and requests),
// injected dynamically and never overwritten during a scheduling cycle.
var InFlightLoadDataKey = plugin.NewDataKey("InFlightLoadDataKey", inflightloadconstants.InFlightLoadProducerType)

// UncachedRequestTokensDataKey carries the projected impact of the current request
// on a specific endpoint. Populated statically during scheduling.
var UncachedRequestTokensDataKey = plugin.NewDataKey("UncachedRequestTokensDataKey", inflightloadconstants.InFlightLoadProducerType)

// InFlightLoad captures the current real-time load of an endpoint as tracked
// by the EPP.
type InFlightLoad struct {
	// Tokens is the in-flight token count this endpoint has committed to,
	// accumulated from past scheduling decisions. Updated by PreRequest (when
	// an endpoint is chosen) and OnEvicted (when its request stream ends);
	// snapshotted into this struct each cycle by InFlightLoadProducer.Produce.
	Tokens int64

	// Requests is the in-flight request count this endpoint has committed to,
	// maintained with the same lifecycle as Tokens.
	Requests int64

	// PendingRequests is the number of in-flight requests whose tokens are still
	// counted in Tokens: until the first chunk, or until end of stream when
	// estimated output tokens are added.
	PendingRequests int64

	// CompletionsPerSecond is the rate at which requests sent to this endpoint
	// finished there, averaged over the producer's completion window.
	// Provisional: it may move to its own attribute, so new consumers should
	// not depend on it.
	CompletionsPerSecond float64

	// KVGrowthTokens is the most KV cache tokens the requests running on this
	// endpoint will need beyond what they hold, if each sequence decodes to its
	// output cap and each request frees its tokens when it ends. Zero unless the
	// producer sets kvGrowthMaxOutputTokens.
	KVGrowthTokens int64
}

// Clone returns an independent copy of the InFlightLoad. The value-copy
// idiom (cp := *l) covers every field automatically; new fields added to
// InFlightLoad do not require updating Clone, as long as they remain value
// types (no slices, maps, or pointers requiring deep copy).
func (l *InFlightLoad) Clone() fwkdl.Cloneable {
	if l == nil {
		return nil
	}
	cp := *l
	return &cp
}

// UncachedRequestTokens represents the projected impact of the current request
// on a specific endpoint, populated statically during scheduling.
type UncachedRequestTokens struct {
	ActiveBlockShadow *ActiveBlockShadow
	// Tokens is a speculative projection: the work the request currently being
	// scheduled would add to this endpoint if it landed here. Includes the
	// uncached input portion (accounting for prefix-cache hits) plus the
	// estimated output when the producer is configured with
	// AddEstimatedOutputTokens=true. Computed fresh by Produce on every cycle
	// from the request being scored and this endpoint's prefix-cache state;
	// never committed to endpoint state and not decremented on stream end.
	// Zero when no request is in scope (e.g., background snapshots).
	Tokens int64
}

// Clone returns an independent copy of the UncachedRequestTokens.
func (u *UncachedRequestTokens) Clone() fwkdl.Cloneable {
	if u == nil {
		return nil
	}
	cp := *u
	if u.ActiveBlockShadow != nil {
		shadow := *u.ActiveBlockShadow
		if u.ActiveBlockShadow.SoleRequestMaxOutputTokens != nil {
			maxOutputTokens := *u.ActiveBlockShadow.SoleRequestMaxOutputTokens
			shadow.SoleRequestMaxOutputTokens = &maxOutputTokens
		}
		cp.ActiveBlockShadow = &shadow
	}
	return &cp
}

// ActiveBlockShadow is a local EPP input-block demand estimate, not backend
// allocation state. It excludes generated output and treats dispatched requests
// as simultaneous commitments even when they are queued.
type ActiveBlockShadow struct {
	OldestReservationAt time.Time `json:"oldestReservationAt,omitempty"`
	Reason              string    `json:"reason,omitempty"`
	BlockSizeTokens     int       `json:"blockSizeTokens"`
	TrackedRequests     int64     `json:"trackedRequests"`
	UnknownRequests     int64     `json:"unknownRequests"`
	// Streamed event counts are progress proxies; they are not guaranteed token counts.
	SoleRequestFirstStreamedEvents int64     `json:"soleRequestFirstStreamedEvents,omitempty"`
	SoleRequestStreamedEvents      int64     `json:"soleRequestStreamedEvents,omitempty"`
	SoleRequestFirstStreamedAt     time.Time `json:"soleRequestFirstStreamedAt,omitempty"`
	SoleRequestLastStreamedAt      time.Time `json:"soleRequestLastStreamedAt,omitempty"`
	ActiveInputBlocks              int64     `json:"activeInputBlocks"`
	RequestInputBlocks             int64     `json:"requestInputBlocks"`
	SharedInputBlocks              int64     `json:"sharedInputBlocks"`
	CachedBlocks                   int64     `json:"cachedBlocks"`
	CachedNotActiveBlocks          int64     `json:"cachedNotActiveBlocks"`
	AdditionalInputBlocks          int64     `json:"additionalInputBlocks"`
	SoleRequestMaxOutputTokens     *int64    `json:"soleRequestMaxOutputTokens,omitempty"`
}
