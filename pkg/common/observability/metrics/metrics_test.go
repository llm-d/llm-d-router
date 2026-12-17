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

package metrics

import (
	"testing"

	"github.com/stretchr/testify/require"
)

// Histogram bucket boundaries are part of a metric's published interface:
// dashboards and recording rules built on histogram_quantile read them, and a
// series whose boundaries move mid-range cannot be aggregated across the
// change. These ladders are therefore fixed, and this test states the values
// so that editing one is a deliberate act rather than a passing thought.
func TestNormalizedLatencyBucketsAreFixed(t *testing.T) {
	require.Equal(t, []float64{
		0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0,
	}, NormalizedLatencyBuckets)
}
