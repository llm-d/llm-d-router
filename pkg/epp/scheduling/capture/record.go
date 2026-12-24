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

// Package capture defines the records of a router profiler capture: one
// record per scheduling decision, written as one line of NDJSON and read by
// tools/doctor. A Recorder runs captures on the router.
package capture

import "time"

// SchemaVersion is the Record version this package defines.
const SchemaVersion = 1

// Record is one scheduling decision. It holds no prompt text, headers or
// session keys: the prompt appears only as its prefix-cache block hashes.
type Record struct {
	SchemaVersion int       `json:"schemaVersion"`
	Time          time.Time `json:"time"`
	RequestID     string    `json:"requestID"`
	// Profile is the scheduling profile that picked Endpoint. A request that
	// several profiles schedule, such as prefill and decode in disaggregated
	// serving, has one record per profile.
	Profile string `json:"profile"`
	// Candidates are the endpoints the picker chose from.
	Candidates []string `json:"candidates"`
	// Endpoint is the endpoint the request was routed to, empty when
	// scheduling failed.
	Endpoint string `json:"endpoint,omitempty"`
	// HashScheme and BlockSize identify how BlockHashes were computed. Hashes
	// are comparable only between records that agree on both.
	HashScheme string `json:"hashScheme"`
	BlockSize  int    `json:"blockSize"`
	// BlockHashes are the prompt's chained block hashes in prompt order: a
	// hash names its block and every block before it.
	BlockHashes []uint64 `json:"blockHashes"`
	// PredictedCachedTokens is the router's predicted prefix hit on Endpoint,
	// in tokens, as EngineCachedTokens counts them. Nil when no prefix
	// producer ran.
	PredictedCachedTokens *int `json:"predictedCachedTokens,omitempty"`
	// EngineCachedTokens is the usage.prompt_tokens_details.cached_tokens the
	// engine returned. Nil when the response did not carry it. When the
	// request ran prefill, only the prefill profile's record holds it.
	EngineCachedTokens *int `json:"engineCachedTokens,omitempty"`
	// Scorers are the profile's scorers in the order the profile runs them.
	// Empty when the capture recorded no scores.
	Scorers []Scorer `json:"scorers,omitempty"`
	// Scores are index-aligned with Candidates, and each entry with Scorers:
	// Scores[i][j] is the score Scorers[j] gave Candidates[i] before the
	// scheduler clamps it to [0, 1], or 0 when that scorer did not score it.
	// A candidate whose entry is empty has a weighted score no higher than
	// any candidate with scores.
	Scores [][]float64 `json:"scores,omitempty"`
	// Picker is the type of the profile's picker.
	Picker string `json:"picker,omitempty"`
	// CandidatesCut is true when Candidates holds only part of the endpoints
	// the picker chose from.
	CandidatesCut bool `json:"candidatesCut,omitempty"`
}

// Scorer is a scorer of a scheduling profile and its weight.
type Scorer struct {
	// Name is the scorer's typed name, as plugin.TypedName.String formats it.
	Name   string  `json:"name"`
	Weight float64 `json:"weight"`
}
