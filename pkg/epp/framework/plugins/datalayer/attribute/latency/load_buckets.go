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

package latency

import (
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
)

// LoadAxis names the coordinate a snapshot's buckets are split on. Both axes are
// published for the same observations, because which one explains latency is a
// property of the workload rather than of the router: tokens track the KV cache
// the running requests occupy, requests track concurrency, and a handful of
// long-context requests load an endpoint far more than many short ones.
type LoadAxis string

const (
	// LoadAxisTokens buckets by the tokens an endpoint has committed to.
	LoadAxisTokens LoadAxis = "tokens"
	// LoadAxisRequests buckets by the requests an endpoint has committed to.
	LoadAxisRequests LoadAxis = "requests"
)

// Percentiles is one distribution's summary. Values are in seconds.
type Percentiles struct {
	// Requests is the decayed observation count the percentiles rest on.
	Requests float64
	// P10 and P50 bound the service floor and the typical latency; P90 and above
	// describe the tail an SLO is measured against.
	P10 float64
	P50 float64
	P90 float64
	P95 float64
	P99 float64
}

// BucketPercentiles is one load bucket's summary: where the bucket sits on the
// load axis, and the distribution of the observations that landed in it.
type BucketPercentiles struct {
	// LoadMin is the bucket's inclusive lower edge, LoadMax its exclusive upper
	// edge. LoadMax of zero means the bucket is unbounded above.
	LoadMin int64
	LoadMax int64
	// MeanLoad is the mean axis value of the observations in this bucket, which
	// is where the bucket sits on the curve. It differs from the nominal range
	// whenever the bucket is unevenly filled.
	MeanLoad float64
	// Percentiles summarise this bucket's observations.
	Percentiles
}

// LoadBuckets is one metric's published distribution: a curve of latency against
// load, plus the distribution the same observations have when the load split is
// ignored.
type LoadBuckets struct {
	// Axis names the coordinate Buckets are split on.
	Axis LoadAxis
	// Buckets are ordered by ascending load. Empty and under-populated buckets
	// are absent.
	Buckets []BucketPercentiles
	// Floor is the load-invariant service floor: a low percentile over a history
	// of the P10 each flush observed. It outlives a quiet spell, so an endpoint
	// that has already calibrated does not read cold again after going briefly
	// idle. Zero when the endpoint has never been in a publishable state.
	Floor float64
	// Overall summarises every observation in the window, ignoring the load
	// split. Buckets divide the same traffic, so a window too sparse to fill any
	// single bucket still answers from this: it is the view a window without
	// buckets would publish, so a sparse endpoint does not read as cold.
	Overall Percentiles
	// TotalRequests counts every observation the window has taken, cumulatively,
	// so an endpoint that has already calibrated does not read cold again after a
	// quiet spell.
	TotalRequests int64
	// CalibrationThreshold is the mass Overall needs before it is published.
	CalibrationThreshold float64
	// BucketThreshold is the mass one bucket needs. It is lower than
	// CalibrationThreshold because a bucket makes a narrower claim.
	BucketThreshold float64
}

// Clone returns an independent copy.
//
// The bucket slice is shared rather than copied. A published snapshot is never
// mutated: the producer replaces the whole snapshot on each flush, so a caller
// holding an earlier one still sees the values it read. The slice is capped at its
// length so an append by a caller allocates instead of writing into shared
// memory. Copying it would cost one allocation per candidate per scheduling
// decision, which at a hundred endpoints is measurable.
func (b *LoadBuckets) Clone() fwkdl.Cloneable {
	if b == nil {
		return nil
	}
	clone := *b
	clone.Buckets = b.Buckets[:len(b.Buckets):len(b.Buckets)]
	return &clone
}
