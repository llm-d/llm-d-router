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

package registry

import (
	"testing"
	"time"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/require"
)

func TestStandingSweepPeriod(t *testing.T) {
	const ms = time.Millisecond
	for _, tc := range []struct {
		name                               string
		positive, negative, explicit, want time.Duration
	}{
		{"disabled", 0, 0, 0, 0},
		{"covered by ordinary sweep", 0, 3 * time.Second, 0, 0},
		{"negative template", 0, 120 * ms, 0, 120 * ms},
		{"positive template", 140 * ms, 0, 700 * ms, 140 * ms},
		{"explicit band", 130 * ms, 500 * ms, 100 * ms, 100 * ms},
		{"submillisecond budget", time.Nanosecond, 0, 0, 100 * ms},
	} {
		t.Run(tc.name, func(t *testing.T) {
			band := func(priority int, short time.Duration) *PriorityBandConfig {
				return mustBand(t, priority, WithBandDefaultRequestTTL(10*time.Second), WithBandStandingRequestTTL(short))
			}
			cfg, err := NewConfig(newTestPriorityBandPolicyDefaults(),
				WithDefaultPriorityBand(band(0, tc.positive)),
				WithDefaultNegativePriorityBand(band(-1, tc.negative)),
				WithPriorityBand(band(2, tc.explicit)),
			)
			require.NoError(t, err)
			reg := NewFlowRegistry(cfg, logr.Discard())
			require.Equal(t, tc.want, reg.StandingSweepPeriod(time.Second))
			reg.ApplyDesiredPriorities(map[int]struct{}{-5: {}, 4: {}})
			for priority, short := range map[int]time.Duration{-5: tc.negative, 4: tc.positive, 2: tc.explicit} {
				require.Equal(t, short > 0 && short < time.Second, reg.NeedsStandingSweep(priority, time.Second))
			}
			reg.ApplyDesiredPriorities(nil)
			require.False(t, reg.NeedsStandingSweep(-5, time.Second))
			require.False(t, reg.NeedsStandingSweep(4, time.Second))
		})
	}
}
