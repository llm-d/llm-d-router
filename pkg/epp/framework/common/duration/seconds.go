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

// Package duration holds helpers for plugin parameters given in seconds.
package duration

import (
	"fmt"
	"math"
	"time"
)

// FromSeconds converts a number of seconds to a positive time.Duration, or
// returns an error when the result is not positive or does not fit. A ticker
// panics on a non-positive interval.
func FromSeconds(field string, seconds float64) (time.Duration, error) {
	if seconds <= 0 {
		return 0, fmt.Errorf("%s must be > 0, got %v", field, seconds)
	}
	// float64(math.MaxInt64) rounds up to 2^63, the first value outside int64.
	nanos := seconds * float64(time.Second)
	if nanos >= float64(math.MaxInt64) {
		return 0, fmt.Errorf("%s %v exceeds the representable duration", field, seconds)
	}
	d := time.Duration(nanos)
	if d <= 0 {
		return 0, fmt.Errorf("%s %v is too small to represent as a duration", field, seconds)
	}
	return d, nil
}

// TTLAndSweep converts a TTL and a sweep interval given in seconds. A zero TTL
// is returned as zero and a negative TTL is an error. A positive TTL and the
// sweep must both convert with FromSeconds.
func TTLAndSweep(ttlField string, ttlSeconds float64, sweepField string, sweepSeconds float64) (ttl, sweep time.Duration, err error) {
	if ttlSeconds < 0 {
		return 0, 0, fmt.Errorf("%s must be >= 0, got %v", ttlField, ttlSeconds)
	}
	if ttlSeconds > 0 {
		if ttl, err = FromSeconds(ttlField, ttlSeconds); err != nil {
			return 0, 0, err
		}
	}
	if sweep, err = FromSeconds(sweepField, sweepSeconds); err != nil {
		return 0, 0, err
	}
	return ttl, sweep, nil
}
