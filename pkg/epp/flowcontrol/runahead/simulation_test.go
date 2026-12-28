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
	"container/heap"
	"context"
	"math"
	"math/rand"
	"sort"
	"testing"
	"time"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/utils/ptr"
	"sigs.k8s.io/controller-runtime/pkg/log"
)

const (
	simDecodeSlots = 16
	simLeaseSec    = 30.0
	simEndSec      = 3600.0
	simWarmSec     = 300.0
	simSeeds       = 5
)

type simEventKind uint8

const (
	simEventTick simEventKind = iota
	simEventPrefilled
	simEventDone
	simEventArrival
)

type simEvent struct {
	at   float64
	seq  uint64
	kind simEventKind
	dur  float64
}

type simEventHeap []simEvent

func (h simEventHeap) Len() int { return len(h) }
func (h simEventHeap) Less(i, j int) bool {
	if h[i].at != h[j].at {
		return h[i].at < h[j].at
	}
	return h[i].seq < h[j].seq
}
func (h simEventHeap) Swap(i, j int) { h[i], h[j] = h[j], h[i] }
func (h *simEventHeap) Push(x any)   { *h = append(*h, x.(simEvent)) }
func (h *simEventHeap) Pop() any {
	old := *h
	n := len(old)
	item := old[n-1]
	*h = old[:n-1]
	return item
}

type simController interface {
	limit() int64
	onPrefilled(d float64)
	onDone()
	onTick(t, sat float64, done int, queued, ahead, active int64, expired int, prefill float64, hasPrefill bool)
}

type simStatic struct{ val int64 }

func (s *simStatic) limit() int64                                                          { return s.val }
func (s *simStatic) onPrefilled(float64)                                                   {}
func (s *simStatic) onDone()                                                               {}
func (s *simStatic) onTick(float64, float64, int, int64, int64, int64, int, float64, bool) {}

// simOldWatermark models the superseded watermark/backoff law from #6281 for
// side-by-side comparison against the feedforward rate controller.
type simOldWatermark struct {
	lim      int64
	maxLimit int64
	high     float64
	low      float64
	rate     float64
	hasR     bool
	n        int
	hard     float64
	cool     float64
}

func (c *simOldWatermark) limit() int64        { return c.lim }
func (c *simOldWatermark) onPrefilled(float64) {}
func (c *simOldWatermark) onDone()             {}
func (c *simOldWatermark) onTick(t, sat float64, done int, queued, ahead, _ int64, expired int, _ float64, _ bool) {
	c.n += done
	if !c.hasR {
		c.rate = float64(done)
		c.hasR = true
	} else {
		c.rate = 0.7*c.rate + 0.3*float64(done)
	}
	if (t < 10 || c.n < 5) && expired == 0 {
		return
	}
	lCap := min(c.maxLimit, max(int64(0), int64(math.Floor(c.rate*simLeaseSec*0.5))))
	cut := func(f float64) int64 {
		next := int64(math.Floor(float64(c.lim) * f))
		if next == c.lim && c.lim > 0 {
			next = c.lim - 1
		}
		return min(next, lCap)
	}
	switch {
	case expired > 0 && t-c.hard >= 2:
		c.lim, c.hard, c.cool = cut(0.5), t, t+10
	case sat > c.high:
		c.lim, c.cool = cut(0.75), max(c.cool, t+5)
	case c.lim > lCap:
		c.lim = lCap
	case t >= c.cool && expired == 0 && sat < c.low && (queued > 0 || ahead >= c.lim) && c.lim < lCap:
		c.lim++
	}
}

// simRound1EMA models the Round-1 controller (alpha=0.30 rate EWMA and
// prefill-unaware lease ceiling floor(rate * 30 s * 0.5)) for comparison.
type simRound1EMA struct {
	lim      int64
	maxLimit int64
	rate     float64
	hasR     bool
	n        int
}

func (c *simRound1EMA) limit() int64        { return c.lim }
func (c *simRound1EMA) onPrefilled(float64) {}
func (c *simRound1EMA) onDone()             {}
func (c *simRound1EMA) onTick(t float64, _ float64, done int, _, _, _ int64, _ int, prefill float64, hasPrefill bool) {
	c.n += done
	if !c.hasR {
		c.rate = float64(done)
		c.hasR = true
	} else {
		c.rate = 0.7*c.rate + 0.3*float64(done)
	}
	if t < 10 || c.n < 5 || !hasPrefill {
		return
	}
	lCap := min(c.maxLimit, max(int64(0), int64(math.Floor(c.rate*simLeaseSec*0.5))))
	target := min(c.maxLimit, max(int64(0), int64(math.Ceil(1.5*c.rate*prefill))))
	c.lim = min(target, lCap)
}

type simRealController struct {
	ctx      context.Context
	base     time.Time
	now      time.Time
	obs      Observation
	curLimit int64
	ctrl     *Controller
}

func newSimRealController(t *testing.T, staticFallback, maxLimit int64) *simRealController {
	t.Helper()
	base := time.Date(2026, 12, 28, 0, 0, 0, 0, time.UTC)
	s := &simRealController{
		ctx:      log.IntoContext(t.Context(), logr.Discard()),
		base:     base,
		now:      base,
		curLimit: staticFallback,
	}
	cfg := DefaultConfig()
	cfg.StaticFallback = staticFallback
	cfg.MaxLimit = ptr.To(maxLimit)
	ctrl, err := NewController(
		cfg,
		simTelemetryFunc(func(context.Context, time.Time) (Observation, error) { return s.obs, nil }),
		simActuatorFunc(func(_ string, limit int64) { s.curLimit = limit }),
		WithClock(func() time.Time { return s.now }),
	)
	require.NoError(t, err)
	s.ctrl = ctrl
	return s
}

type simTelemetryFunc func(context.Context, time.Time) (Observation, error)

func (f simTelemetryFunc) Sample(ctx context.Context, now time.Time) (Observation, error) {
	return f(ctx, now)
}

type simActuatorFunc func(string, int64)

func (f simActuatorFunc) SetRunAheadLimit(stage string, limit int64) { f(stage, limit) }

func (s *simRealController) limit() int64 { return s.curLimit }
func (s *simRealController) onPrefilled(d float64) {
	s.ctrl.RecordPrefillDuration(time.Duration(d * float64(time.Second)))
}
func (s *simRealController) onDone() { s.ctrl.RecordDecodeCompletion() }
func (s *simRealController) onTick(t, _ float64, _ int, _, _, active int64, _ int, _ float64, _ bool) {
	s.now = s.base.Add(time.Duration(t * float64(time.Second)))
	s.obs = Observation{DecodeEndpointCount: 1, ActiveDecode: active, TelemetryFresh: true}
	s.ctrl.Step(s.ctx)
}

type simResult struct {
	busy  float64
	p99   float64
	lost  float64
	limit float64
}

type simScenario struct {
	name          string
	prefillSec    float64
	decodeMeanAt  func(t float64) float64
	bursty        bool
	maxLimit      int64
	assertMinBusy float64
	assertMaxLost float64
}

func runSim(ctl simController, sc simScenario, seed int64) simResult {
	rng := rand.New(rand.NewSource(seed)) //nolint:gosec // deterministic simulation seed
	ev := &simEventHeap{{at: 1.0, seq: 0, kind: simEventTick}}
	heap.Init(ev)
	seq := uint64(1)
	push := func(at float64, kind simEventKind, dur float64) {
		seq++
		heap.Push(ev, simEvent{at: at, seq: seq, kind: kind, dur: dur})
	}

	var (
		t, last        float64
		pre, running   int64
		wait           []float64
		waits          []float64
		busy, capacity float64
		done, expired  int
		tp             float64
		hasTP          bool
		limSum         float64
		ticks          int
		admittedN      int
		lostN          int
		queued         int64
	)

	scheduleNextArrival := func(now float64) {
		// 30s idle [0, 30), then 60s burst [30, 90) at 3 req/s Poisson.
		const cycle = 90.0
		const idle = 30.0
		const rate = 3.0
		pos := math.Mod(now, cycle)
		start := now
		if pos < idle {
			start = now + (idle - pos)
		}
		for {
			next := start + rng.ExpFloat64()/rate
			if math.Mod(next, cycle) >= idle {
				push(next, simEventArrival, 0)
				return
			}
			// Jump to the start of the next burst window.
			start = next + (idle - math.Mod(next, cycle))
		}
	}

	admit := func() {
		for running+int64(len(wait))+pre < simDecodeSlots+ctl.limit() {
			if sc.bursty {
				if queued == 0 {
					return
				}
				queued--
			}
			pre++
			d := sc.prefillSec * (0.9 + 0.2*rng.Float64())
			push(t+d, simEventPrefilled, d)
		}
	}

	if sc.bursty {
		scheduleNextArrival(0)
	}
	admit()

	for t < simEndSec && ev.Len() > 0 {
		e := heap.Pop(ev).(simEvent)
		if e.at > simWarmSec {
			dt := e.at - max(last, simWarmSec)
			busy += float64(running) * dt
			capacity += simDecodeSlots * dt
		}
		last, t = e.at, e.at

		switch e.kind {
		case simEventArrival:
			queued++
			scheduleNextArrival(t)
		case simEventPrefilled:
			pre--
			if !hasTP {
				tp, hasTP = e.dur, true
			} else {
				tp = 0.9*tp + 0.1*e.dur
			}
			ctl.onPrefilled(e.dur)
			wait = append(wait, t)
		case simEventDone:
			running--
			done++
			ctl.onDone()
		case simEventTick:
			qFlag := int64(1)
			if sc.bursty {
				qFlag = queued
			}
			ctl.onTick(t, float64(running+int64(len(wait)))/simDecodeSlots, done, qFlag, pre, running+int64(len(wait)), expired, tp, hasTP)
			if t > simWarmSec {
				limSum += float64(ctl.limit())
				ticks++
			}
			done, expired = 0, 0
			push(t+1.0, simEventTick, 0)
		}

		for len(wait) > 0 && running < simDecodeSlots {
			w := t - wait[0]
			wait = wait[1:]
			if t > simWarmSec {
				waits = append(waits, w)
				admittedN++
				if w > simLeaseSec {
					lostN++
				}
			}
			if w > simLeaseSec {
				expired++
			}
			running++
			push(t+rng.ExpFloat64()*sc.decodeMeanAt(t), simEventDone, 0)
		}
		admit()
	}

	var p99 float64
	if len(waits) > 0 {
		sort.Float64s(waits)
		p99 = waits[int(float64(len(waits))*0.99)]
	}
	return simResult{
		busy:  100 * busy / max(capacity, 1e-9),
		p99:   p99,
		lost:  100 * float64(lostN) / float64(max(admittedN, 1)),
		limit: limSum / float64(max(ticks, 1)),
	}
}

func TestSimulation(t *testing.T) {
	scenarios := []simScenario{
		{
			name:          "prefill_2s_decode_8s",
			prefillSec:    2.0,
			decodeMeanAt:  func(float64) float64 { return 8.0 },
			maxLimit:      256,
			assertMinBusy: 98.0,
			assertMaxLost: 0.0,
		},
		{
			name:          "prefill_18s_decode_8s",
			prefillSec:    18.0,
			decodeMeanAt:  func(float64) float64 { return 8.0 },
			maxLimit:      256,
			assertMinBusy: 97.5,
			assertMaxLost: 0.0,
		},
		{
			name:          "prefill_25s_decode_8s",
			prefillSec:    25.0,
			decodeMeanAt:  func(float64) float64 { return 8.0 },
			maxLimit:      256,
			assertMinBusy: 97.0,
			// Rare exponential decode tail crossings occur at 25s prefill / 0.25 safety.
			assertMaxLost: 0.1,
		},
		{
			name:          "prefill_40s_decode_8s",
			prefillSec:    40.0,
			decodeMeanAt:  func(float64) float64 { return 8.0 },
			maxLimit:      256,
			assertMinBusy: 96.0,
			assertMaxLost: 1.0,
		},
		{
			name:       "regime_switch_8s_60s",
			prefillSec: 2.0,
			decodeMeanAt: func(t float64) float64 {
				if int(t/600)%2 == 1 {
					return 60.0
				}
				return 8.0
			},
			maxLimit:      16,
			assertMinBusy: 98.0,
			assertMaxLost: 0.15,
		},
		{
			name:          "bursty_30s_idle_60s_burst",
			prefillSec:    2.0,
			decodeMeanAt:  func(float64) float64 { return 8.0 },
			bursty:        true,
			maxLimit:      16,
			assertMinBusy: 97.0,
			assertMaxLost: 0.0,
		},
	}

	for _, sc := range scenarios {
		t.Run(sc.name, func(t *testing.T) {
			variants := []struct {
				label string
				make  func() simController
			}{
				{label: "fixed_0", make: func() simController { return &simStatic{val: 0} }},
				{label: "old_watermark_0.70_0.90", make: func() simController {
					return &simOldWatermark{lim: 4, maxLimit: sc.maxLimit, high: 0.90, low: 0.70, hard: -1e9, cool: -1e9}
				}},
				{label: "round1_ema_no_prefill_cap", make: func() simController {
					return &simRound1EMA{lim: 4, maxLimit: sc.maxLimit}
				}},
				{label: "converged_controller", make: func() simController { return newSimRealController(t, 4, sc.maxLimit) }},
			}

			t.Logf("scenario=%s maxLimit=%d", sc.name, sc.maxLimit)
			t.Logf("| Policy | Decode busy | p99 wait (s) | Lease lost | Mean limit |")
			t.Logf("| --- | ---: | ---: | ---: | ---: |")
			var converged simResult
			for _, v := range variants {
				var avg simResult
				for seed := range simSeeds {
					r := runSim(v.make(), sc, int64(seed))
					avg.busy += r.busy
					avg.p99 += r.p99
					avg.lost += r.lost
					avg.limit += r.limit
				}
				avg.busy /= simSeeds
				avg.p99 /= simSeeds
				avg.lost /= simSeeds
				avg.limit /= simSeeds
				t.Logf("| %s | %.1f%% | %.1f | %.2f%% | %.1f |", v.label, avg.busy, avg.p99, avg.lost, avg.limit)
				if v.label == "converged_controller" {
					converged = avg
				}
			}

			assert.GreaterOrEqual(t, converged.busy, sc.assertMinBusy)
			assert.LessOrEqual(t, converged.lost, sc.assertMaxLost)
		})
	}
}
