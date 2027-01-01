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

// Package trafficsplit holds the traffic split model shared by the
// disaggregatedset-rollout-screener, which splits across vLLM revisions, and
// the coordinator epp-split step, which splits across EPP versions: routes
// that pin a header value to a target, fixed percents, and a sticky weighted
// pick.
package trafficsplit

import (
	"encoding/binary"
	"fmt"
	"math"
	"slices"
	"strings"

	"github.com/cespare/xxhash/v2"
)

// PercentRoundoff bounds the float error in a sum of percent values: percent
// is a map, so the addition order, and with it the sum's last bits, varies.
const PercentRoundoff = 1e-9

// Route sends requests whose Header value is in Values to To.
type Route struct {
	// To is the target. Its meaning, and whether it may be empty, is up to
	// the user of the route.
	To string `json:"to,omitempty"`
	// Header is the request header to match, lowercased by Validate.
	Header string   `json:"header,omitempty"`
	Values []string `json:"values"`
	// valueSet holds Values for the per-request lookup; Validate fills it.
	valueSet map[string]struct{}
}

// Validate checks Values, lowercases Header, defaults it to defaultHeader, and
// prepares Matches. field prefixes the error messages.
func (r *Route) Validate(field, defaultHeader string) error {
	if len(r.Values) == 0 {
		return fmt.Errorf("%s.values must list at least one value", field)
	}
	if slices.Contains(r.Values, "") {
		return fmt.Errorf("%s.values must not have an empty value", field)
	}
	r.Header = strings.ToLower(r.Header)
	if r.Header == "" {
		r.Header = defaultHeader
	}
	r.valueSet = make(map[string]struct{}, len(r.Values))
	for _, value := range r.Values {
		r.valueSet[value] = struct{}{}
	}
	return nil
}

// Matches reports whether value, the request's Header value, is in Values.
// An empty value never matches.
func (r *Route) Matches(value string) bool {
	if value == "" {
		return false
	}
	_, ok := r.valueSet[value]
	return ok
}

// ValidatePercent checks that every target is named, every percent is within
// [0, 100], and the percents sum to at most 100. field prefixes the error
// messages.
func ValidatePercent(field string, percent map[string]float64) error {
	sum := 0.0
	for target, value := range percent {
		if target == "" {
			return fmt.Errorf("%s must not have an empty target", field)
		}
		if math.IsNaN(value) || value < 0 || value > 100 {
			return fmt.Errorf("%s[%q]=%v must be within [0, 100]", field, target, value)
		}
		sum += value
	}
	if sum > 100+PercentRoundoff {
		return fmt.Errorf("%s sums to %v, more than 100", field, sum)
	}
	return nil
}

// Pick selects a target in proportion to shares using weighted rendezvous
// hashing (-ln(u) / share, lowest wins). Changing one target's share or
// removing it only moves keys to or from that target; keys on the remaining
// targets stay put regardless of target names or count. Targets with a
// non-positive or non-finite share are skipped; it returns "" when none is left.
func Pick(shares map[string]float64, key uint64) string {
	best := ""
	bestScore := math.Inf(1)
	for target, share := range shares {
		if math.IsNaN(share) || math.IsInf(share, 0) || share <= 0 {
			continue
		}
		score := Score(key, target, share)
		if best == "" || score < bestScore || (score == bestScore && target < best) {
			best = target
			bestScore = score
		}
	}
	return best
}

// Score is the weighted rendezvous score of key on target; lower wins.
func Score(key uint64, target string, share float64) float64 {
	var digest xxhash.Digest
	digest.Reset()
	var buf [8]byte
	binary.LittleEndian.PutUint64(buf[:], key)
	_, _ = digest.Write(buf[:])
	_, _ = digest.WriteString(target)
	// Map the top 53 hash bits onto (0, 1] so math.Log is finite and <= 0.
	u := float64((digest.Sum64()>>11)+1) / (1 << 53)
	return -math.Log(u) / share
}
