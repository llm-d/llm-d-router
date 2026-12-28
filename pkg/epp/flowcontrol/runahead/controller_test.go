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

package runahead

import (
	"context"
	"errors"
	"sync"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/utils/ptr"
	"sigs.k8s.io/controller-runtime/pkg/log"
	ctrlmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"

	fwkfc "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	eppmetrics "github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

type fakeClock struct {
	mu  sync.Mutex
	now time.Time
}

func newFakeClock() *fakeClock {
	return &fakeClock{now: time.Date(2026, 12, 27, 0, 0, 0, 0, time.UTC)}
}

func (f *fakeClock) Now() time.Time {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.now
}

func (f *fakeClock) Advance(d time.Duration) {
	f.mu.Lock()
	f.now = f.now.Add(d)
	f.mu.Unlock()
}

type fakeSource struct {
	mu  sync.Mutex
	obs Observation
	err error
}

func newHealthySource(activeDecode int64) *fakeSource {
	return &fakeSource{
		obs: Observation{
			DecodeEndpointCount: 2,
			ActiveDecode:        activeDecode,
			TelemetryFresh:      true,
		},
	}
}

func (s *fakeSource) Set(obs Observation, err error) {
	s.mu.Lock()
	s.obs = obs
	s.err = err
	s.mu.Unlock()
}

func (s *fakeSource) Sample(context.Context, time.Time) (Observation, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.obs, s.err
}

type actuatorCall struct {
	stage string
	limit int64
}

type fakeActuator struct {
	mu    sync.Mutex
	calls []actuatorCall
}

func (a *fakeActuator) SetRunAheadLimit(stage string, limit int64) {
	a.mu.Lock()
	a.calls = append(a.calls, actuatorCall{stage: stage, limit: limit})
	a.mu.Unlock()
}

func (a *fakeActuator) Calls() []actuatorCall {
	a.mu.Lock()
	defer a.mu.Unlock()
	out := make([]actuatorCall, len(a.calls))
	copy(out, a.calls)
	return out
}

func (a *fakeActuator) Reset() {
	a.mu.Lock()
	a.calls = nil
	a.mu.Unlock()
}

type panickingActuator struct{}

func (panickingActuator) SetRunAheadLimit(string, int64) {
	panic("actuator failure")
}

type recordingObserver struct {
	mu        sync.Mutex
	decisions []Decision
}

func (o *recordingObserver) Observe(d Decision) {
	o.mu.Lock()
	o.decisions = append(o.decisions, d)
	o.mu.Unlock()
}

func (o *recordingObserver) Decisions() []Decision {
	o.mu.Lock()
	defer o.mu.Unlock()
	out := make([]Decision, len(o.decisions))
	copy(out, o.decisions)
	return out
}

type testHarness struct {
	t        *testing.T
	ctx      context.Context
	clock    *fakeClock
	source   *fakeSource
	actuator *fakeActuator
	observer *recordingObserver
	ctrl     *Controller
}

func newTestHarness(t *testing.T, mutate func(*Config)) *testHarness {
	t.Helper()
	cfg := DefaultConfig()
	cfg.StaticFallback = 4
	if mutate != nil {
		mutate(&cfg)
	}
	clock := newFakeClock()
	src := newHealthySource(8)
	act := &fakeActuator{}
	obs := &recordingObserver{}
	ctrl, err := NewController(cfg, src, act, WithClock(clock.Now), WithObserver(obs))
	require.NoError(t, err)
	return &testHarness{
		t:        t,
		ctx:      log.IntoContext(t.Context(), logr.Discard()),
		clock:    clock,
		source:   src,
		actuator: act,
		observer: obs,
		ctrl:     ctrl,
	}
}

func (h *testHarness) recordCompletions(n int) {
	for range n {
		h.ctrl.RecordDecodeCompletion()
	}
}

func (h *testHarness) tick(d time.Duration) Decision {
	h.clock.Advance(d)
	return h.ctrl.Step(h.ctx)
}

func (h *testHarness) warmUp(completionsPerTick int, prefill time.Duration) Decision {
	var d Decision
	for range 10 {
		h.recordCompletions(completionsPerTick)
		if prefill > 0 {
			h.ctrl.RecordPrefillDuration(prefill)
		}
		d = h.tick(time.Second)
	}
	return d
}

func TestNewControllerValidationAndInitialSeed(t *testing.T) {
	t.Parallel()
	src := newHealthySource(1)
	act := &fakeActuator{}

	badCfg := DefaultConfig()
	badCfg.MinSamples = 0
	_, err := NewController(badCfg, src, act)
	require.Error(t, err)

	_, err = NewController(DefaultConfig(), nil, act)
	require.Error(t, err)

	_, err = NewController(DefaultConfig(), src, nil)
	require.Error(t, err)

	_, err = NewController(DefaultConfig(), src, act, WithStage(""))
	require.Error(t, err)

	h := newTestHarness(t, func(c *Config) {
		c.StaticFallback = 4
	})
	assert.Empty(t, h.actuator.Calls())
	assert.Equal(t, int64(4), h.ctrl.State().Limit)
	assert.Equal(t, int64(16), h.ctrl.State().LittlesLawCap)
	assert.Equal(t, ReasonColdStart, h.ctrl.State().LastReason)

	// Cold-start hold with no change must not invoke the actuator.
	d := h.tick(time.Second)
	assert.False(t, d.Changed)
	assert.Equal(t, int64(4), d.Limit)
	assert.Equal(t, ReasonHold, d.Reason)
	assert.Empty(t, h.actuator.Calls())
}

func TestColdStartGuards(t *testing.T) {
	t.Parallel()

	t.Run("holds_until_warmup_window_completes", func(t *testing.T) {
		t.Parallel()
		h := newTestHarness(t, nil)
		for range 9 {
			h.recordCompletions(2)
			h.ctrl.RecordPrefillDuration(2 * time.Second)
			d := h.tick(time.Second)
			assert.Equal(t, int64(4), d.Limit)
			assert.False(t, d.Changed)
			assert.Equal(t, ReasonHold, d.Reason)
		}
		assert.Empty(t, h.actuator.Calls())

		// Tick 10 exits WarmupWindow: rate=2/s, prefill=2s -> ceil(1.5*2*2)=6.
		h.recordCompletions(2)
		h.ctrl.RecordPrefillDuration(2 * time.Second)
		d := h.tick(time.Second)
		assert.True(t, d.Changed)
		assert.Equal(t, int64(6), d.Limit)
		assert.Equal(t, ReasonRateTarget, d.Reason)
		assert.Equal(t, []actuatorCall{{stage: fwkfc.SaturationStageDecode, limit: 6}}, h.actuator.Calls())
	})

	t.Run("holds_until_min_samples_met", func(t *testing.T) {
		t.Parallel()
		h := newTestHarness(t, func(c *Config) {
			c.MinSamples = 5
		})
		h.ctrl.RecordPrefillDuration(2 * time.Second)
		h.recordCompletions(4)
		d := h.tick(10 * time.Second)
		assert.Equal(t, int64(4), d.Limit)
		assert.False(t, d.Changed)

		h.recordCompletions(1)
		d = h.tick(time.Second)
		assert.Equal(t, ReasonRateTarget, d.Reason)
		assert.True(t, d.Changed)
	})

	t.Run("holds_until_prefill_duration_observed", func(t *testing.T) {
		t.Parallel()
		h := newTestHarness(t, nil)
		d := h.warmUp(2, 0)
		assert.Equal(t, int64(4), d.Limit)
		assert.False(t, d.Changed)
		assert.Equal(t, 0.0, d.PrefillDurationSeconds)

		h.ctrl.RecordPrefillDuration(2 * time.Second)
		h.recordCompletions(2)
		d = h.tick(time.Second)
		assert.True(t, d.Changed)
		assert.Equal(t, int64(6), d.Limit)
		assert.Equal(t, ReasonRateTarget, d.Reason)
		assert.InDelta(t, 2.0, d.PrefillDurationSeconds, 1e-9)
	})
}

func TestRateTargetLeaseCapAndBounds(t *testing.T) {
	t.Parallel()

	t.Run("rate_target_and_steady_hold_skip_actuator", func(t *testing.T) {
		t.Parallel()
		h := newTestHarness(t, nil)
		d := h.warmUp(2, 2*time.Second)
		assert.Equal(t, int64(6), d.Limit)
		assert.Equal(t, int64(16), d.LittlesLawCap)
		assert.Equal(t, ReasonRateTarget, d.Reason)
		assert.True(t, d.Changed)

		h.actuator.Reset()
		h.recordCompletions(2)
		h.ctrl.RecordPrefillDuration(2 * time.Second)
		d = h.tick(time.Second)
		assert.Equal(t, int64(6), d.Limit)
		assert.False(t, d.Changed)
		assert.Equal(t, ReasonHold, d.Reason)
		assert.Empty(t, h.actuator.Calls())
	})

	t.Run("kv_lease_cap_bounds_long_prefill_target", func(t *testing.T) {
		t.Parallel()
		h := newTestHarness(t, func(c *Config) {
			c.MaxLimit = ptr.To(int64(64))
		})
		// rate=2/s, prefill=18s, TTL=30s, safety=0.25 -> target=ceil(1.5*2*18)=54, cap=floor(2*(18+7.5))=51.
		d := h.warmUp(2, 18*time.Second)
		assert.Equal(t, int64(51), d.LittlesLawCap)
		assert.Equal(t, int64(51), d.Limit)
		assert.Equal(t, ReasonLittlesLawCap, d.Reason)
		assert.True(t, d.Changed)
	})

	t.Run("max_limit_clamps_both_target_and_cap", func(t *testing.T) {
		t.Parallel()
		h := newTestHarness(t, func(c *Config) {
			c.MaxLimit = ptr.To(int64(5))
		})
		d := h.warmUp(2, 2*time.Second)
		assert.Equal(t, int64(5), d.LittlesLawCap)
		assert.Equal(t, int64(5), d.Limit)
		assert.Equal(t, ReasonRateTarget, d.Reason)
	})

	t.Run("min_limit_clamps_low_rate", func(t *testing.T) {
		t.Parallel()
		h := newTestHarness(t, func(c *Config) {
			c.MinLimit = 2
			c.StaticFallback = 2
			c.RateWindow = time.Second
			c.PrefillEWMAAlpha = 1.0
		})
		h.warmUp(2, 2*time.Second)
		// Drop rate to 0.05/s -> rawCap=floor(0.05*(2+7.5))=0 -> clamped to MinLimit=2.
		h.recordCompletions(1)
		d := h.tick(20 * time.Second)
		assert.Equal(t, int64(2), d.LittlesLawCap)
		assert.Equal(t, int64(2), d.Limit)
		assert.Equal(t, ReasonRateTarget, d.Reason)
	})

	t.Run("explicit_zero_max_limit_holds_zero", func(t *testing.T) {
		t.Parallel()
		h := newTestHarness(t, func(c *Config) {
			c.MinLimit = 0
			c.StaticFallback = 0
			c.MaxLimit = ptr.To(int64(0))
		})
		d := h.warmUp(4, 2*time.Second)
		assert.Equal(t, int64(0), d.Limit)
		assert.Equal(t, int64(0), d.LittlesLawCap)
		assert.False(t, d.Changed)
		assert.Empty(t, h.actuator.Calls())
	})
}

func TestIdleBurstAndStallTransitions(t *testing.T) {
	t.Parallel()

	t.Run("default_idle_never_decays_to_zero_and_retains_prefill", func(t *testing.T) {
		t.Parallel()
		h := newTestHarness(t, nil)
		d := h.warmUp(2, 2*time.Second)
		require.Equal(t, int64(6), d.Limit)

		h.source.Set(Observation{DecodeEndpointCount: 2, ActiveDecode: 0, TelemetryFresh: true}, nil)
		for i := range 45 {
			d = h.tick(time.Second)
			assert.Equal(t, int64(4), d.Limit, "tick %d", i)
			assert.Equal(t, 0.0, d.DecodeRate, "tick %d", i)
			assert.InDelta(t, 2.0, d.PrefillDurationSeconds, 1e-9, "tick %d", i)
			if i == 0 {
				assert.True(t, d.Changed)
				assert.Equal(t, ReasonIdleFallback, d.Reason)
			} else {
				assert.False(t, d.Changed)
				assert.Equal(t, ReasonHold, d.Reason)
			}
		}
	})

	t.Run("cold_idle_burst_does_not_drop_to_zero", func(t *testing.T) {
		t.Parallel()
		h := newTestHarness(t, nil)
		h.source.Set(Observation{DecodeEndpointCount: 2, ActiveDecode: 0, TelemetryFresh: true}, nil)
		h.recordCompletions(5)
		h.ctrl.RecordPrefillDuration(2 * time.Second)
		h.tick(time.Second)

		for range 8 {
			h.tick(time.Second)
		}
		h.source.Set(Observation{DecodeEndpointCount: 2, ActiveDecode: 2, TelemetryFresh: true}, nil)
		d := h.tick(time.Second)
		assert.Equal(t, int64(4), d.Limit)
		assert.Equal(t, 0.0, d.DecodeRate)
		assert.Equal(t, ReasonHold, d.Reason)
		assert.Empty(t, h.actuator.Calls())
	})

	t.Run("recovery_idle_burst_does_not_drop_to_zero", func(t *testing.T) {
		t.Parallel()
		h := newTestHarness(t, nil)
		h.warmUp(1, 2*time.Second)

		h.source.Set(Observation{DecodeEndpointCount: 2, ActiveDecode: 2, TelemetryFresh: false}, nil)
		for range 7 {
			h.tick(time.Second)
		}
		// Recovery tick 1 is idle and must clear decodeRate before returning.
		h.source.Set(Observation{DecodeEndpointCount: 2, ActiveDecode: 0, TelemetryFresh: true}, nil)
		r1 := h.tick(time.Second)
		assert.True(t, r1.Degraded)
		assert.Equal(t, 0.0, r1.DecodeRate)

		// Recovery tick 2 begins a burst with ActiveDecode=2 and 0 completions.
		h.source.Set(Observation{DecodeEndpointCount: 2, ActiveDecode: 2, TelemetryFresh: true}, nil)
		r2 := h.tick(time.Second)
		assert.False(t, r2.Degraded)
		assert.Equal(t, int64(4), r2.Limit)
		assert.Equal(t, ReasonHold, r2.Reason)
	})

	t.Run("stall_grace_drops_to_min_limit", func(t *testing.T) {
		t.Parallel()
		h := newTestHarness(t, nil)
		d := h.warmUp(2, 2*time.Second)
		require.Equal(t, int64(6), d.Limit)

		// First 4 active zero-completion ticks remain inside StallGrace (5s).
		for i := range 4 {
			d = h.tick(time.Second)
			assert.GreaterOrEqual(t, d.Limit, int64(1), "tick %d", i)
			assert.NotEqual(t, ReasonStalled, d.Reason)
		}
		// Fifth second reaches StallGrace -> MinLimit (0).
		d = h.tick(time.Second)
		assert.True(t, d.Changed)
		assert.Equal(t, int64(0), d.Limit)
		assert.Equal(t, int64(0), d.LittlesLawCap)
		assert.Equal(t, ReasonStalled, d.Reason)
	})
}

func TestDegradedOutageAndTwoTickRecovery(t *testing.T) {
	t.Parallel()

	t.Run("unhealthy_conditions_degrade_and_require_two_healthy_ticks", func(t *testing.T) {
		t.Parallel()
		h := newTestHarness(t, nil)
		d := h.warmUp(2, 2*time.Second)
		require.Equal(t, int64(6), d.Limit)

		cases := []struct {
			name string
			obs  Observation
			err  error
		}{
			{name: "source_error", obs: Observation{DecodeEndpointCount: 2, TelemetryFresh: true}, err: errors.New("boom")},
			{name: "zero_endpoints", obs: Observation{DecodeEndpointCount: 0, TelemetryFresh: true}},
			{name: "stale_telemetry", obs: Observation{DecodeEndpointCount: 2, TelemetryFresh: false}},
		}

		for _, tc := range cases {
			h.source.Set(tc.obs, tc.err)
			d = h.tick(time.Second)
			assert.True(t, d.Degraded, tc.name)
			assert.Equal(t, int64(4), d.Limit, tc.name)
			assert.Equal(t, ReasonDegradedStatic, d.Reason, tc.name)
		}

		h.source.Set(Observation{DecodeEndpointCount: 2, ActiveDecode: 8, TelemetryFresh: true}, nil)
		h.recordCompletions(2)
		h.ctrl.RecordPrefillDuration(2 * time.Second)
		r1 := h.tick(time.Second)
		assert.True(t, r1.Degraded)
		assert.Equal(t, int64(4), r1.Limit)
		assert.Equal(t, ReasonDegradedStatic, r1.Reason)

		h.recordCompletions(2)
		h.ctrl.RecordPrefillDuration(2 * time.Second)
		r2 := h.tick(time.Second)
		assert.False(t, r2.Degraded)
		assert.GreaterOrEqual(t, r2.Limit, int64(1))
	})

	t.Run("outage_decays_rate_and_stalls_on_recovery", func(t *testing.T) {
		t.Parallel()
		h := newTestHarness(t, nil)
		h.warmUp(2, 2*time.Second)

		h.source.Set(Observation{DecodeEndpointCount: 2, ActiveDecode: 4, TelemetryFresh: false}, nil)
		for range 60 {
			h.tick(time.Second)
		}
		assert.Equal(t, 0.0, h.ctrl.State().DecodeRate)

		h.source.Set(Observation{DecodeEndpointCount: 2, ActiveDecode: 4, TelemetryFresh: true}, nil)
		r1 := h.tick(time.Second)
		assert.True(t, r1.Degraded)
		assert.Equal(t, int64(4), r1.Limit)

		r2 := h.tick(time.Second)
		assert.False(t, r2.Degraded)
		assert.Equal(t, int64(0), r2.Limit)
		assert.Equal(t, ReasonStalled, r2.Reason)
	})

	t.Run("cold_degraded_completions_and_prefill_counted_without_replay", func(t *testing.T) {
		t.Parallel()
		h := newTestHarness(t, func(c *Config) {
			c.RateWindow = time.Second
			c.PrefillEWMAAlpha = 1.0
		})
		h.source.Set(Observation{DecodeEndpointCount: 2, ActiveDecode: 4, TelemetryFresh: false}, nil)
		for range 10 {
			h.recordCompletions(2)
			h.ctrl.RecordPrefillDuration(2 * time.Second)
			d := h.tick(time.Second)
			assert.True(t, d.Degraded)
			assert.Equal(t, int64(4), d.Limit)
		}
		assert.InDelta(t, 2.0, h.ctrl.State().DecodeRate, 1e-9)
		assert.InDelta(t, 2.0, h.ctrl.State().PrefillDurationSeconds, 1e-9)

		// Zero new completions on recovery ticks must not replay old samples.
		h.source.Set(Observation{DecodeEndpointCount: 2, ActiveDecode: 4, TelemetryFresh: true}, nil)
		h.tick(time.Second)
		r2 := h.tick(time.Second)
		assert.False(t, r2.Degraded)
		assert.Equal(t, 0.0, r2.DecodeRate)
	})
}

func TestElapsedIntervalDelayedAndBackwardClock(t *testing.T) {
	t.Parallel()

	t.Run("delayed_first_and_later_100s_ticks_report_exact_rate", func(t *testing.T) {
		t.Parallel()
		h := newTestHarness(t, func(c *Config) {
			c.RateWindow = time.Second
			c.PrefillEWMAAlpha = 1.0
		})
		h.recordCompletions(10)
		h.ctrl.RecordPrefillDuration(3 * time.Second)
		first := h.tick(100 * time.Second)
		assert.InDelta(t, 0.1, first.DecodeRate, 1e-9)
		assert.Equal(t, int64(1), first.LittlesLawCap)
		assert.Equal(t, int64(1), first.Limit)

		h.recordCompletions(10)
		later := h.tick(100 * time.Second)
		assert.InDelta(t, 0.1, later.DecodeRate, 1e-9)
		assert.Equal(t, int64(1), later.LittlesLawCap)
	})

	t.Run("backward_clock_falls_back_to_control_interval", func(t *testing.T) {
		t.Parallel()
		h := newTestHarness(t, func(c *Config) {
			c.RateWindow = time.Second
			c.PrefillEWMAAlpha = 1.0
		})
		h.recordCompletions(2)
		h.ctrl.RecordPrefillDuration(2 * time.Second)
		d := h.tick(-5 * time.Second)
		assert.InDelta(t, 2.0, d.DecodeRate, 1e-9)
	})

	t.Run("sub_tick_jitter_clamped_to_quarter_interval", func(t *testing.T) {
		t.Parallel()
		h := newTestHarness(t, func(c *Config) {
			c.RateWindow = time.Second
		})
		h.recordCompletions(1)
		d := h.tick(10 * time.Millisecond)
		assert.InDelta(t, 4.0, d.DecodeRate, 1e-9)
	})
}

func TestRunOverlapGuardAndCancelledTick(t *testing.T) {
	t.Parallel()
	synctest.Test(t, func(t *testing.T) {
		cfg := DefaultConfig()
		cfg.StaticFallback = 4
		entered := make(chan struct{})
		release := make(chan struct{})
		var calls atomic.Int32

		src := &blockingSource{
			onSample: func() {
				if calls.Add(1) == 1 {
					close(entered)
					<-release
				}
			},
		}
		ctrl, err := NewController(cfg, src, &fakeActuator{}, WithClock(time.Now))
		require.NoError(t, err)

		ctx, cancel := context.WithCancel(t.Context())
		done1 := make(chan struct{})
		go func() {
			defer close(done1)
			ctrl.Run(ctx)
		}()

		time.Sleep(cfg.ControlInterval)
		synctest.Wait()
		<-entered

		// Overlapping Run returns immediately without entering Sample.
		done2 := make(chan struct{})
		go func() {
			defer close(done2)
			ctrl.Run(ctx)
		}()
		synctest.Wait()
		<-done2
		assert.Equal(t, int32(1), calls.Load())

		time.Sleep(cfg.ControlInterval)
		synctest.Wait()
		cancel()
		close(release)
		synctest.Wait()
		<-done1
		assert.Equal(t, int32(1), calls.Load())
	})
}

func TestRunCancelledWithReadyTickSkipsSecondStep(t *testing.T) {
	t.Parallel()
	for range 50 {
		synctest.Test(t, func(t *testing.T) {
			cfg := DefaultConfig()
			cfg.StaticFallback = 4
			entered := make(chan struct{})
			release := make(chan struct{})
			var calls atomic.Int32

			src := &blockingSource{
				onSample: func() {
					if calls.Add(1) == 1 {
						close(entered)
						<-release
					}
				},
			}
			ctrl, err := NewController(cfg, src, &fakeActuator{}, WithClock(time.Now))
			require.NoError(t, err)

			ctx, cancel := context.WithCancel(t.Context())
			done := make(chan struct{})
			go func() {
				defer close(done)
				ctrl.Run(ctx)
			}()

			time.Sleep(cfg.ControlInterval)
			synctest.Wait()
			<-entered

			// Advance one more interval so ticker.C and ctx.Done() are both ready.
			time.Sleep(cfg.ControlInterval)
			synctest.Wait()
			cancel()
			close(release)
			synctest.Wait()
			<-done
			assert.Equal(t, int32(1), calls.Load())
		})
	}
}

func TestZeroRateGraceHoldsCurrentLimit(t *testing.T) {
	t.Run("repro_a_alpha_one_no_spike_or_skipped_adjustment", func(t *testing.T) {
		eppmetrics.Register()
		eppmetrics.Reset()
		t.Cleanup(eppmetrics.Reset)

		obs := NewPrometheusObserver("grace-audit", "decode")
		defer obs.Close()

		h := newTestHarness(t, func(c *Config) {
			c.RateWindow = time.Second
			c.StaticFallback = 16
		})
		h.ctrl.observer = obs

		warm := h.warmUp(1, time.Second)
		require.Equal(t, int64(2), warm.Limit)
		require.Equal(t, int64(8), warm.LittlesLawCap)
		require.Equal(t, ReasonRateTarget, warm.Reason)

		gap := h.tick(time.Second)
		assert.Equal(t, int64(2), gap.Limit)
		assert.Equal(t, int64(2), gap.LittlesLawCap)
		assert.False(t, gap.Changed)
		assert.Equal(t, ReasonHold, gap.Reason)
		assert.Len(t, h.actuator.Calls(), 1)

		var stalled Decision
		for range 4 {
			stalled = h.tick(time.Second)
		}
		assert.True(t, stalled.Changed)
		assert.Equal(t, int64(0), stalled.Limit)
		assert.Equal(t, ReasonStalled, stalled.Reason)
		assert.Equal(t, []actuatorCall{
			{stage: fwkfc.SaturationStageDecode, limit: 2},
			{stage: fwkfc.SaturationStageDecode, limit: 0},
		}, h.actuator.Calls())

		families, err := ctrlmetrics.Registry.Gather()
		require.NoError(t, err)
		var total float64
		for _, fam := range families {
			if fam.GetName() == "llm_d_epp_flow_control_run_ahead_adjustments_total" {
				for _, m := range fam.GetMetric() {
					total += m.GetCounter().GetValue()
				}
			}
		}
		assert.Equal(t, 2.0, total)
	})

	t.Run("repro_b_slow_rate_decay_no_spike_before_stall", func(t *testing.T) {
		h := newTestHarness(t, func(c *Config) {
			c.RateWindow = 30 * time.Second
			c.StallGrace = 30 * time.Second
			c.StaticFallback = 8
			c.MinLimit = 0
			c.MaxLimit = ptr.To(int64(16))
		})
		h.source.Set(Observation{DecodeEndpointCount: 2, ActiveDecode: 2, TelemetryFresh: true}, nil)

		var d Decision
		for range 6 {
			h.recordCompletions(1)
			h.ctrl.RecordPrefillDuration(time.Second)
			d = h.tick(50 * time.Second)
		}
		require.Equal(t, int64(0), d.Limit)
		require.Equal(t, int64(0), d.LittlesLawCap)

		for i := range 30 {
			d = h.tick(time.Second)
			assert.Equal(t, int64(0), d.Limit, "tick %d", i+1)
			assert.False(t, d.Changed, "tick %d", i+1)
			assert.False(t, d.Changed && d.Reason == ReasonHold, "tick %d", i+1)
		}
	})
}

func TestPrefillMeanIntegralBoundary(t *testing.T) {
	t.Parallel()

	t.Run("exact_100ms_yields_target_3", func(t *testing.T) {
		t.Parallel()
		h := newTestHarness(t, nil)
		for range 10 {
			h.recordCompletions(20)
			for range 20 {
				h.ctrl.RecordPrefillDuration(100 * time.Millisecond)
			}
			h.tick(time.Second)
		}
		state := h.ctrl.State()
		assert.Equal(t, 0.1, state.PrefillDurationSeconds)
		assert.Equal(t, int64(3), state.Limit)
		assert.Equal(t, ReasonRateTarget, state.LastReason)
	})

	t.Run("above_100ms_yields_target_4", func(t *testing.T) {
		t.Parallel()
		h := newTestHarness(t, nil)
		for range 10 {
			h.recordCompletions(20)
			for range 20 {
				h.ctrl.RecordPrefillDuration(100*time.Millisecond + time.Microsecond)
			}
			h.tick(time.Second)
		}
		state := h.ctrl.State()
		assert.Greater(t, state.PrefillDurationSeconds, 0.1)
		assert.Equal(t, int64(4), state.Limit)
	})

	t.Run("alpha_one_sharp_transition_exact_100ms", func(t *testing.T) {
		t.Parallel()
		h := newTestHarness(t, func(c *Config) {
			c.RateWindow = time.Second
			c.PrefillEWMAAlpha = 1.0
		})
		h.warmUp(20, 2*time.Second)

		h.recordCompletions(20)
		for range 20 {
			h.ctrl.RecordPrefillDuration(100 * time.Millisecond)
		}
		exact := h.tick(time.Second)
		assert.Equal(t, 0.1, exact.PrefillDurationSeconds)
		assert.Equal(t, int64(3), exact.Limit)
		assert.Equal(t, ReasonRateTarget, exact.Reason)

		h.recordCompletions(20)
		for range 20 {
			h.ctrl.RecordPrefillDuration(100*time.Millisecond + time.Microsecond)
		}
		above := h.tick(time.Second)
		assert.Greater(t, above.PrefillDurationSeconds, 0.1)
		assert.Equal(t, int64(4), above.Limit)
	})
}

func TestRateWindow(t *testing.T) {
	t.Parallel()

	t.Run("exact_sliding_window_mean_and_eviction", func(t *testing.T) {
		t.Parallel()
		rw, err := newRateWindow(30*time.Second, 250*time.Millisecond)
		require.NoError(t, err)
		require.Equal(t, 121, len(rw.buf))

		for range 30 {
			assert.InDelta(t, 2.0, rw.add(2, time.Second), 1e-12)
		}
		for i := range 5 {
			want := float64((30-(i+1))*2+(i+1)*4) / 30.0
			assert.InDelta(t, want, rw.add(4, time.Second), 1e-12)
		}
	})

	t.Run("sub_tick_ring_wraparound", func(t *testing.T) {
		t.Parallel()
		rw, err := newRateWindow(30*time.Second, 250*time.Millisecond)
		require.NoError(t, err)
		for range 200 {
			assert.InDelta(t, 4.0, rw.add(1, 250*time.Millisecond), 1e-12)
		}
		assert.Equal(t, uint64(120), rw.totalCompletions)
		assert.Equal(t, uint64(30*time.Second), rw.totalNanos)
	})

	t.Run("delayed_100s_tick_evicted_by_1s_tick", func(t *testing.T) {
		t.Parallel()
		rw, err := newRateWindow(30*time.Second, 250*time.Millisecond)
		require.NoError(t, err)
		assert.InDelta(t, 0.1, rw.add(10, 100*time.Second), 1e-12)
		assert.InDelta(t, 2.0, rw.add(2, time.Second), 1e-12)
		assert.Equal(t, 1, rw.count)
	})

	t.Run("saturation_and_eviction_recompute", func(t *testing.T) {
		t.Parallel()
		rw, err := newRateWindow(3*time.Second, time.Second)
		require.NoError(t, err)
		const maxU64 = ^uint64(0)
		rw.add(maxU64-1, time.Second)
		rw.add(10, time.Second)
		require.True(t, rw.saturated)
		require.Equal(t, maxU64, rw.totalCompletions)

		// Adding two more 1s entries evicts the maxU64-1 entry, clearing saturation to exact sum 17.
		rw.add(5, time.Second)
		rw.add(2, time.Second)
		require.False(t, rw.saturated)
		require.Equal(t, uint64(17), rw.totalCompletions)
		require.Equal(t, uint64(3*time.Second), rw.totalNanos)

		// Full-buffer eviction while saturated also recomputes accurately.
		rw2, err := newRateWindow(3*time.Second, time.Second)
		require.NoError(t, err)
		rw2.add(maxU64, 500*time.Millisecond)
		rw2.add(maxU64, 500*time.Millisecond)
		rw2.add(1, 500*time.Millisecond)
		rw2.add(2, 500*time.Millisecond)
		require.True(t, rw2.saturated)
		rw2.add(3, 500*time.Millisecond)
		require.True(t, rw2.saturated)
		rw2.add(4, 2*time.Second)
		require.False(t, rw2.saturated)
		require.Equal(t, uint64(9), rw2.totalCompletions)
	})

	t.Run("degraded_ticks_flush_window_to_zero", func(t *testing.T) {
		t.Parallel()
		h := newTestHarness(t, nil)
		h.warmUp(2, 2*time.Second)
		require.InDelta(t, 2.0, h.ctrl.State().DecodeRate, 1e-9)

		h.source.Set(Observation{DecodeEndpointCount: 2, ActiveDecode: 4, TelemetryFresh: false}, nil)
		for range 30 {
			h.tick(time.Second)
		}
		assert.Equal(t, 0.0, h.ctrl.State().DecodeRate)
	})
}

type blockingSource struct {
	onSample func()
}

func (b *blockingSource) Sample(context.Context, time.Time) (Observation, error) {
	if b.onSample != nil {
		b.onSample()
	}
	return Observation{DecodeEndpointCount: 1, ActiveDecode: 1, TelemetryFresh: true}, nil
}

func TestRunPreCancelledCtxSkipsStep(t *testing.T) {
	t.Parallel()
	var calls atomic.Int32
	src := &blockingSource{
		onSample: func() { calls.Add(1) },
	}
	ctrl, err := NewController(DefaultConfig(), src, &fakeActuator{})
	require.NoError(t, err)
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	ctrl.Run(ctx)
	assert.Equal(t, int32(0), calls.Load())
}

func TestActuatorPanicLeavesStateUnchanged(t *testing.T) {
	t.Parallel()
	cfg := DefaultConfig()
	cfg.StaticFallback = 4
	clock := newFakeClock()
	ctrl, err := NewController(cfg, newHealthySource(8), panickingActuator{}, WithClock(clock.Now))
	require.NoError(t, err)

	ctx := log.IntoContext(t.Context(), logr.Discard())
	ctrl.RecordPrefillDuration(2 * time.Second)
	for range 5 {
		ctrl.RecordDecodeCompletion()
	}
	clock.Advance(10 * time.Second)

	func() {
		defer func() {
			assert.Equal(t, "actuator failure", recover())
		}()
		ctrl.Step(ctx)
	}()

	state := ctrl.State()
	assert.Equal(t, int64(4), state.Limit)
	assert.Equal(t, ReasonColdStart, state.LastReason)
}

func TestConcurrentRecordersExactAndStress(t *testing.T) {
	t.Parallel()

	t.Run("exact_concurrent_completions", func(t *testing.T) {
		t.Parallel()
		h := newTestHarness(t, func(c *Config) {
			c.RateWindow = time.Second
		})
		const writers = 16
		const perWriter = 10_000
		var wg sync.WaitGroup
		wg.Add(writers)
		for range writers {
			go func() {
				defer wg.Done()
				for range perWriter {
					h.ctrl.RecordDecodeCompletion()
				}
			}()
		}
		wg.Wait()

		d := h.tick(time.Second)
		assert.InDelta(t, float64(writers*perWriter), d.DecodeRate, 1e-6)
	})

	t.Run("exact_concurrent_prefill_durations_and_clamping", func(t *testing.T) {
		t.Parallel()
		h := newTestHarness(t, func(c *Config) {
			c.PrefillEWMAAlpha = 1.0
		})
		// Non-positive durations are ignored.
		h.ctrl.RecordPrefillDuration(0)
		h.ctrl.RecordPrefillDuration(-time.Second)

		const writers = 16
		const perWriter = 5_000
		var wg sync.WaitGroup
		wg.Add(writers)
		for range writers {
			go func() {
				defer wg.Done()
				for range perWriter {
					h.ctrl.RecordPrefillDuration(2 * time.Second)
				}
			}()
		}
		wg.Wait()
		require.Equal(t, uint64(writers*perWriter), h.ctrl.prefillCount)
		require.Equal(t, 2.0*writers*perWriter, h.ctrl.prefillSumSec)

		d := h.tick(time.Second)
		assert.InDelta(t, 2.0, d.PrefillDurationSeconds, 1e-9)

		// Mixed batch verifies non-positive filtering, exact sum, and 24h capping.
		for _, sample := range []time.Duration{0, -time.Second, time.Second, 3 * time.Second, 2 * time.Second, 48 * time.Hour} {
			h.ctrl.RecordPrefillDuration(sample)
		}
		require.Equal(t, uint64(4), h.ctrl.prefillCount)
		require.Equal(t, 86406.0, h.ctrl.prefillSumSec)
		d = h.tick(time.Second)
		assert.Equal(t, 21601.5, d.PrefillDurationSeconds)
	})

	t.Run("concurrent_prefill_drain_conservation", func(t *testing.T) {
		t.Parallel()
		h := newTestHarness(t, nil)
		const writers = 16
		const perWriter = 5_000
		var wg sync.WaitGroup
		done := make(chan struct{})
		for range writers {
			wg.Add(1)
			go func() {
				defer wg.Done()
				for range perWriter {
					h.ctrl.RecordPrefillDuration(2 * time.Second)
				}
			}()
		}
		go func() {
			wg.Wait()
			close(done)
		}()

		var totalCount uint64
		var totalSum float64
		drain := func() {
			s, n := h.ctrl.drainPrefillSamples()
			require.Equal(t, float64(2*n), s)
			totalSum += s
			totalCount += n
		}
	loop:
		for {
			select {
			case <-done:
				drain()
				break loop
			default:
				drain()
			}
		}
		require.Equal(t, uint64(writers*perWriter), totalCount)
		require.Equal(t, 2.0*writers*perWriter, totalSum)
	})

	t.Run("concurrent_run_recorders_and_state_reads", func(t *testing.T) {
		t.Parallel()
		cfg := DefaultConfig()
		cfg.ControlInterval = MinControlInterval
		cfg.WarmupWindow = MinControlInterval
		cfg.StaticFallback = 4
		ctrl, err := NewController(cfg, newHealthySource(4), &fakeActuator{})
		require.NoError(t, err)

		ctx, cancel := context.WithCancel(log.IntoContext(t.Context(), logr.Discard()))
		var wg sync.WaitGroup
		wg.Add(1)
		go func() {
			defer wg.Done()
			ctrl.Run(ctx)
		}()
		for range 4 {
			wg.Add(1)
			go func() {
				defer wg.Done()
				for range 500 {
					ctrl.RecordDecodeCompletion()
					ctrl.RecordPrefillDuration(time.Second)
					_ = ctrl.State()
				}
			}()
		}
		cancel()
		wg.Wait()
	})
}

func TestPrometheusObserver(t *testing.T) {
	eppmetrics.Register()
	eppmetrics.Reset()
	t.Cleanup(eppmetrics.Reset)

	obs := NewPrometheusObserver("pool-runahead", "decode")
	obs.Observe(Decision{
		Limit:         6,
		PrevLimit:     4,
		LittlesLawCap: 16,
		DecodeRate:    2.0,
		Degraded:      false,
		Changed:       true,
		Reason:        ReasonRateTarget,
	})
	obs.Observe(Decision{
		Limit:         6,
		PrevLimit:     6,
		LittlesLawCap: 16,
		DecodeRate:    2.0,
		Degraded:      false,
		Changed:       false,
		Reason:        ReasonHold,
	})

	families, err := ctrlmetrics.Registry.Gather()
	require.NoError(t, err)
	got := make(map[string]float64)
	for _, fam := range families {
		for _, m := range fam.GetMetric() {
			switch fam.GetName() {
			case "llm_d_epp_flow_control_run_ahead_limit",
				"llm_d_epp_flow_control_run_ahead_littles_law_cap",
				"llm_d_epp_flow_control_run_ahead_decode_rate_per_second",
				"llm_d_epp_flow_control_run_ahead_degraded":
				got[fam.GetName()] = m.GetGauge().GetValue()
			case "llm_d_epp_flow_control_run_ahead_adjustments_total":
				got[fam.GetName()] += m.GetCounter().GetValue()
			}
		}
	}
	assert.Equal(t, 6.0, got["llm_d_epp_flow_control_run_ahead_limit"])
	assert.Equal(t, 16.0, got["llm_d_epp_flow_control_run_ahead_littles_law_cap"])
	assert.Equal(t, 2.0, got["llm_d_epp_flow_control_run_ahead_decode_rate_per_second"])
	assert.Equal(t, 0.0, got["llm_d_epp_flow_control_run_ahead_degraded"])
	assert.Equal(t, 1.0, got["llm_d_epp_flow_control_run_ahead_adjustments_total"])

	obs.Close()
	families, err = ctrlmetrics.Registry.Gather()
	require.NoError(t, err)
	for _, fam := range families {
		if fam.GetName() == "llm_d_epp_flow_control_run_ahead_limit" {
			assert.Empty(t, fam.GetMetric())
		}
	}
}

func BenchmarkRecordDecodeCompletion(b *testing.B) {
	ctrl, err := NewController(DefaultConfig(), newHealthySource(4), &fakeActuator{})
	if err != nil {
		b.Fatal(err)
	}
	for b.Loop() {
		ctrl.RecordDecodeCompletion()
	}
}

func BenchmarkRecordPrefillDuration(b *testing.B) {
	ctrl, err := NewController(DefaultConfig(), newHealthySource(4), &fakeActuator{})
	if err != nil {
		b.Fatal(err)
	}
	for b.Loop() {
		ctrl.RecordPrefillDuration(2 * time.Second)
	}
}

func BenchmarkControllerStep(b *testing.B) {
	cfg := DefaultConfig()
	cfg.StaticFallback = 4
	clock := newFakeClock()
	ctrl, err := NewController(cfg, newHealthySource(8), &fakeActuator{}, WithClock(clock.Now))
	if err != nil {
		b.Fatal(err)
	}
	ctx := log.IntoContext(b.Context(), logr.Discard())
	for range 10 {
		ctrl.RecordDecodeCompletion()
		ctrl.RecordDecodeCompletion()
		ctrl.RecordPrefillDuration(2 * time.Second)
		clock.Advance(time.Second)
		ctrl.Step(ctx)
	}
	for b.Loop() {
		ctrl.RecordDecodeCompletion()
		ctrl.RecordDecodeCompletion()
		ctrl.RecordPrefillDuration(2 * time.Second)
		clock.Advance(time.Second)
		ctrl.Step(ctx)
	}
}
