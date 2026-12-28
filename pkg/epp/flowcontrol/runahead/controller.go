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
	"math"
	"sync"
	"sync/atomic"
	"time"

	utilruntime "k8s.io/apimachinery/pkg/util/runtime"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	fwkfc "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
)

const (
	// healthyRecoveryTicks is the number of consecutive healthy ticks required
	// to clear degraded mode.
	healthyRecoveryTicks = 2
	// minDTSubdivisions divides ControlInterval to bound the shortest interval
	// used for sub-tick rate samples and ring-buffer sizing.
	minDTSubdivisions = 4
	// maxRateWindowCapacity caps preallocated ring-buffer slots under valid configs.
	maxRateWindowCapacity = int64(MaxRateWindow/(MinControlInterval/minDTSubdivisions)) + 2
	// maxPrefillDurationSample caps individual prefill duration observations so
	// an outlier cannot poison the EWMA or overflow accumulated seconds.
	maxPrefillDurationSample = 24 * time.Hour
)

// Actuator applies updated run-ahead limits for a pipeline stage.
// Its signature matches StageHoldTracker.SetRunAheadLimit.
// Implementations must be synchronous and non-reentrant (do not call Step or
// Run from inside SetRunAheadLimit; calling State is safe).
type Actuator interface {
	SetRunAheadLimit(stage string, limit int64)
}

// Observation is one sampled telemetry snapshot consumed by Controller.Step.
type Observation struct {
	DecodeEndpointCount int
	ActiveDecode        int64
	TelemetryFresh      bool
}

// TelemetrySource supplies periodic observations for the control loop.
// Implementations must be synchronous and non-reentrant (do not call Step or
// Run from inside Sample; calling State is safe).
type TelemetrySource interface {
	Sample(ctx context.Context, now time.Time) (Observation, error)
}

// Observer receives the outcome of each control tick.
// Implementations must be synchronous and non-reentrant (do not call Step or
// Run from inside Observe; calling State is safe).
type Observer interface {
	Observe(decision Decision)
}

type noopObserver struct{}

func (noopObserver) Observe(Decision) {}

// Reason identifies the control rule that produced a Decision.
type Reason string

const (
	ReasonHold           Reason = "hold"
	ReasonRateTarget     Reason = "rate_target"
	ReasonLittlesLawCap  Reason = "littles_law_cap"
	ReasonStalled        Reason = "stalled"
	ReasonIdleFallback   Reason = "idle_fallback"
	ReasonColdStart      Reason = "cold_start"
	ReasonDegradedStatic Reason = "degraded_static"
)

// Decision summarizes the result of a single Step call.
type Decision struct {
	Limit                  int64
	PrevLimit              int64
	LittlesLawCap          int64
	DecodeRate             float64
	PrefillDurationSeconds float64
	Degraded               bool
	Changed                bool
	Reason                 Reason
}

// State is a thread-safe read-only snapshot of the controller's latest state.
type State struct {
	Limit                  int64
	LittlesLawCap          int64
	DecodeRate             float64
	PrefillDurationSeconds float64
	Degraded               bool
	LastReason             Reason
}

// Option configures optional Controller behavior.
type Option func(*controllerOptions)

type controllerOptions struct {
	stage    string
	clock    func() time.Time
	observer Observer
}

// WithStage overrides the stage name passed to Actuator.SetRunAheadLimit.
// Defaults to fwkfc.SaturationStageDecode.
func WithStage(stage string) Option {
	return func(o *controllerOptions) {
		o.stage = stage
	}
}

// WithClock overrides the clock used for tick timestamps and warmup.
// Defaults to time.Now.
func WithClock(clock func() time.Time) Option {
	return func(o *controllerOptions) {
		if clock != nil {
			o.clock = clock
		}
	}
}

// WithObserver attaches a Decision sink. Defaults to a no-op observer.
func WithObserver(observer Observer) Option {
	return func(o *controllerOptions) {
		if observer != nil {
			o.observer = observer
		}
	}
}

type rateSample struct {
	completions uint64
	dtNanos     uint64
}

// rateWindow tracks decode completion throughput over a bounded sliding time
// window using a preallocated ring buffer with zero per-tick allocations.
type rateWindow struct {
	buf              []rateSample
	head             int
	count            int
	maxNanos         uint64
	totalCompletions uint64
	totalNanos       uint64
	saturated        bool
}

func newRateWindow(window, minDT time.Duration) (rateWindow, error) {
	windowNanos := window.Nanoseconds()
	minDTNanos := minDT.Nanoseconds()
	if windowNanos <= 0 || minDTNanos <= 0 || window > MaxRateWindow {
		return rateWindow{}, errors.New("invalid rate window parameters")
	}
	slots := (windowNanos + minDTNanos - 1) / minDTNanos
	if slots < 1 || slots > maxRateWindowCapacity {
		return rateWindow{}, errors.New("rate window capacity out of bounds")
	}
	capacity := int(slots) + 1
	return rateWindow{
		buf:      make([]rateSample, capacity),
		maxNanos: uint64(windowNanos), //#nosec G115 -- validated > 0 above
	}, nil
}

func (w *rateWindow) add(completions uint64, dt time.Duration) float64 {
	if dt <= 0 || len(w.buf) == 0 {
		return w.rate()
	}
	dtNanos := uint64(dt.Nanoseconds()) //#nosec G115 -- dt > 0 checked above
	needRecompute := false

	if w.count == len(w.buf) {
		needRecompute = w.evictOldest() || needRecompute
	}
	idx := (w.head + w.count) % len(w.buf)
	w.buf[idx] = rateSample{completions: completions, dtNanos: dtNanos}
	w.count++
	w.totalNanos += dtNanos
	if !needRecompute {
		if w.totalCompletions > math.MaxUint64-completions {
			w.totalCompletions = math.MaxUint64
			w.saturated = true
		} else {
			w.totalCompletions += completions
		}
	}

	for w.count > 1 && w.totalNanos > w.maxNanos {
		needRecompute = w.evictOldest() || needRecompute
	}
	if needRecompute {
		w.recomputeCompletions()
	}
	return w.rate()
}

func (w *rateWindow) evictOldest() bool {
	oldest := w.buf[w.head]
	w.head = (w.head + 1) % len(w.buf)
	w.count--
	w.totalNanos -= oldest.dtNanos
	if w.saturated {
		return true
	}
	w.totalCompletions -= oldest.completions
	return false
}

func (w *rateWindow) recomputeCompletions() {
	var sum uint64
	saturated := false
	for i := range w.count {
		c := w.buf[(w.head+i)%len(w.buf)].completions
		if sum > math.MaxUint64-c {
			sum = math.MaxUint64
			saturated = true
			break
		}
		sum += c
	}
	w.totalCompletions = sum
	w.saturated = saturated
}

func (w *rateWindow) rate() float64 {
	if w.totalNanos == 0 || w.totalCompletions == 0 {
		return 0
	}
	return float64(w.totalCompletions) / (float64(w.totalNanos) / float64(time.Second))
}

func (w *rateWindow) reset() {
	w.head = 0
	w.count = 0
	w.totalCompletions = 0
	w.totalNanos = 0
	w.saturated = false
}

// Controller adjusts a stage's run-ahead limit on a fixed control interval.
// NewController assumes the actuator starts at cfg.StaticFallback and invokes
// Actuator.SetRunAheadLimit only when a tick changes the active limit.
// Callbacks (TelemetrySource, Actuator, Observer) must be synchronous and
// non-reentrant; they may read State but must not invoke Step or Run.
type Controller struct {
	cfg            Config
	maxLimit       int64
	minSamples     uint64
	minDT          time.Duration
	stage          string
	source         TelemetrySource
	actuator       Actuator
	observer       Observer
	clock          func() time.Time
	staticFallback int64
	startedAt      time.Time

	completions atomic.Uint64
	running     atomic.Bool

	// prefillMu is a leaf lock protecting the (sum, count) pair so draining
	// never splits a sample across ticks or overflows integer nanoseconds.
	// It is never held across stepMu, stateMu, or external callbacks.
	prefillMu      sync.Mutex
	prefillSumSec  float64
	prefillSumComp float64
	prefillCount   uint64

	// stepMu serializes Step calls without blocking State readers.
	stepMu           sync.Mutex
	currentLimit     int64
	littlesLawCap    int64
	rateWindow       rateWindow
	decodeRate       float64
	prefillDuration  float64
	hasPrefill       bool
	degraded         bool
	healthyStreak    int
	totalCompletions uint64
	lastTick         time.Time
	lastCompletionAt time.Time
	activeSince      time.Time

	// stateMu guards snapshot only and is never held across external calls.
	stateMu  sync.RWMutex
	snapshot State
}

// NewController validates inputs and returns an initialized Controller.
// The actuator is assumed to be seeded at cfg.StaticFallback; SetRunAheadLimit
// is invoked only when a subsequent Step changes the limit.
func NewController(cfg Config, source TelemetrySource, actuator Actuator, opts ...Option) (*Controller, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	if cfg.MinSamples < 1 {
		return nil, errors.New("minSamples must be at least 1")
	}
	if source == nil {
		return nil, errors.New("telemetry source is required")
	}
	if actuator == nil {
		return nil, errors.New("actuator is required")
	}

	o := controllerOptions{
		stage:    fwkfc.SaturationStageDecode,
		clock:    time.Now,
		observer: noopObserver{},
	}
	for _, opt := range opts {
		if opt != nil {
			opt(&o)
		}
	}
	if o.stage == "" {
		return nil, errors.New("stage must not be empty")
	}

	maxLimit := *cfg.MaxLimit
	minSamples := uint64(cfg.MinSamples) //#nosec G115 -- validated >= 1 above
	minDT := max(cfg.ControlInterval/minDTSubdivisions, time.Duration(1))
	rw, err := newRateWindow(cfg.RateWindow, minDT)
	if err != nil {
		return nil, err
	}
	startedAt := o.clock()
	fallback := clampInt64(cfg.StaticFallback, cfg.MinLimit, maxLimit)
	initial := State{
		Limit:                  fallback,
		LittlesLawCap:          maxLimit,
		DecodeRate:             0,
		PrefillDurationSeconds: 0,
		Degraded:               false,
		LastReason:             ReasonColdStart,
	}
	return &Controller{
		cfg:            cfg,
		maxLimit:       maxLimit,
		minSamples:     minSamples,
		minDT:          minDT,
		stage:          o.stage,
		source:         source,
		actuator:       actuator,
		observer:       o.observer,
		clock:          o.clock,
		staticFallback: fallback,
		startedAt:      startedAt,
		lastTick:       startedAt,
		currentLimit:   fallback,
		littlesLawCap:  maxLimit,
		rateWindow:     rw,
		snapshot:       initial,
	}, nil
}

// RecordDecodeCompletion increments the pending decode completion counter.
// It is lock-free and allocation-free on the request hot path.
func (c *Controller) RecordDecodeCompletion() {
	c.completions.Add(1)
}

// RecordPrefillDuration records a single completed prefill duration sample.
// Non-positive durations are ignored, and durations above 24 hours are capped.
// It uses a leaf mutex to keep (sum, count) drains exact with zero allocations.
func (c *Controller) RecordPrefillDuration(d time.Duration) {
	if d <= 0 {
		return
	}
	if d > maxPrefillDurationSample {
		d = maxPrefillDurationSample
	}
	secs := d.Seconds()
	c.prefillMu.Lock()
	if c.prefillCount < math.MaxUint64 {
		y := secs - c.prefillSumComp
		t := c.prefillSumSec + y
		c.prefillSumComp = (t - c.prefillSumSec) - y
		c.prefillSumSec = t
		c.prefillCount++
	}
	c.prefillMu.Unlock()
}

func (c *Controller) drainPrefillSamples() (sumSec float64, count uint64) {
	c.prefillMu.Lock()
	sumSec = c.prefillSumSec
	count = c.prefillCount
	c.prefillSumSec = 0
	c.prefillSumComp = 0
	c.prefillCount = 0
	c.prefillMu.Unlock()
	return sumSec, count
}

// State returns a snapshot of the controller's latest state.
func (c *Controller) State() State {
	c.stateMu.RLock()
	s := c.snapshot
	c.stateMu.RUnlock()
	return s
}

// Run executes Step on every ControlInterval tick until ctx is cancelled.
// Run owns ticks exclusively while active: overlapping Run calls return
// immediately, and callers must not interleave manual Step calls with Run.
func (c *Controller) Run(ctx context.Context) {
	if !c.running.CompareAndSwap(false, true) {
		return
	}
	defer c.running.Store(false)
	defer utilruntime.HandleCrashWithLogger(log.FromContext(ctx))
	if ctx.Err() != nil {
		return
	}
	ticker := time.NewTicker(c.cfg.ControlInterval)
	defer ticker.Stop()

	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			if ctx.Err() != nil {
				return
			}
			c.Step(ctx)
		}
	}
}

// Step runs one deterministic control tick and returns the resulting Decision.
// Callers must not interleave manual Step calls with an active Run loop.
func (c *Controller) Step(ctx context.Context) Decision {
	c.stepMu.Lock()
	defer c.stepMu.Unlock()

	now := c.clock()
	completions := c.completions.Swap(0)
	prefillSumSec, prefillCount := c.drainPrefillSamples()
	prevLimit := c.currentLimit

	// Always account for local completions and prefill samples before checking
	// external telemetry health so outages neither freeze decodeRate nor drop
	// real local observations.
	dt := c.elapsedInterval(now)
	c.totalCompletions = saturatingAdd(c.totalCompletions, completions)
	if completions > 0 {
		c.lastCompletionAt = now
	}
	c.decodeRate = c.rateWindow.add(completions, dt)
	if prefillCount > 0 {
		meanSec := prefillSumSec / float64(prefillCount)
		if isFinite(meanSec) && meanSec > 0 {
			if !c.hasPrefill || c.cfg.PrefillEWMAAlpha == 1 {
				c.prefillDuration = meanSec
				c.hasPrefill = true
			} else {
				c.prefillDuration += c.cfg.PrefillEWMAAlpha * (meanSec - c.prefillDuration)
			}
		}
	}
	c.lastTick = now

	obs, err := c.source.Sample(ctx, now)
	healthy := err == nil && obs.DecodeEndpointCount > 0 && obs.TelemetryFresh
	if !healthy {
		c.degraded = true
		c.healthyStreak = 0
		return c.commit(ctx, prevLimit, c.staticFallback, c.littlesLawCap, ReasonDegradedStatic)
	}

	activeDecode := max(obs.ActiveDecode, 0)
	if activeDecode > 0 {
		if c.activeSince.IsZero() {
			c.activeSince = now
		}
	} else {
		c.activeSince = time.Time{}
		if completions == 0 {
			// Clear window rate before recovery-tick-1 and cold-start returns so
			// the first tick of a fresh burst keeps fallback headroom for StallGrace.
			// Retain prefillDuration so bursts immediately know expected prefill time.
			c.rateWindow.reset()
			c.decodeRate = 0
		}
	}

	if c.degraded {
		c.healthyStreak++
		if c.healthyStreak < healthyRecoveryTicks {
			return c.commit(ctx, prevLimit, c.staticFallback, c.littlesLawCap, ReasonDegradedStatic)
		}
		c.degraded = false
		c.healthyStreak = 0
	}

	if activeDecode == 0 && completions == 0 {
		return c.commit(ctx, prevLimit, c.staticFallback, c.staticFallback, changeOrHold(prevLimit, c.staticFallback, ReasonIdleFallback))
	}

	if now.Sub(c.startedAt) < c.cfg.WarmupWindow ||
		c.totalCompletions < c.minSamples ||
		!c.hasPrefill ||
		c.prefillDuration <= 0 {
		return c.commit(ctx, prevLimit, c.staticFallback, c.maxLimit, changeOrHold(prevLimit, c.staticFallback, ReasonColdStart))
	}

	if activeDecode > 0 && completions == 0 {
		stallRef := maxTime(c.activeSince, c.lastCompletionAt)
		if !stallRef.IsZero() && now.Sub(stallRef) >= c.cfg.StallGrace {
			return c.commit(ctx, prevLimit, c.cfg.MinLimit, c.cfg.MinLimit, changeOrHold(prevLimit, c.cfg.MinLimit, ReasonStalled))
		}
	}

	if c.decodeRate == 0 {
		// Fresh burst out of idle within StallGrace: hold the active limit
		// until the first completion seeds decodeRate.
		return c.commit(ctx, prevLimit, c.currentLimit, c.currentLimit, ReasonHold)
	}

	leaseWindowSec := c.prefillDuration + c.cfg.KVLeaseTTL.Seconds()*c.cfg.SafetyFactor
	rawCap := math.Floor(c.decodeRate * leaseWindowSec)
	lCap := clampFloatToInt64(rawCap, c.cfg.MinLimit, c.maxLimit)
	rawTarget := math.Ceil(c.cfg.PrefillMargin * c.decodeRate * c.prefillDuration)
	target := clampFloatToInt64(rawTarget, c.cfg.MinLimit, c.maxLimit)

	var next int64
	var adjReason Reason
	if target > lCap {
		next = lCap
		adjReason = ReasonLittlesLawCap
	} else {
		next = target
		adjReason = ReasonRateTarget
	}
	return c.commit(ctx, prevLimit, next, lCap, changeOrHold(prevLimit, next, adjReason))
}

func (c *Controller) elapsedInterval(now time.Time) time.Duration {
	elapsed := now.Sub(c.lastTick)
	if elapsed <= 0 {
		return c.cfg.ControlInterval
	}
	if elapsed < c.minDT {
		return c.minDT
	}
	return elapsed
}

func (c *Controller) commit(ctx context.Context, prevLimit, nextLimit, lCap int64, reason Reason) Decision {
	finalLimit := clampInt64(nextLimit, c.cfg.MinLimit, c.maxLimit)
	changed := finalLimit != prevLimit

	// Actuate before publishing state so a panicking actuator recovered by a
	// caller does not leave currentLimit/snapshot ahead of the applied value.
	if changed {
		c.actuator.SetRunAheadLimit(c.stage, finalLimit)
	}

	c.currentLimit = finalLimit
	c.littlesLawCap = lCap

	c.stateMu.Lock()
	c.snapshot = State{
		Limit:                  finalLimit,
		LittlesLawCap:          lCap,
		DecodeRate:             c.decodeRate,
		PrefillDurationSeconds: c.prefillDuration,
		Degraded:               c.degraded,
		LastReason:             reason,
	}
	c.stateMu.Unlock()

	if changed {
		log.FromContext(ctx).V(logging.DEFAULT).Info("Updated adaptive run-ahead limit",
			"stage", c.stage,
			"prevLimit", prevLimit,
			"limit", finalLimit,
			"littlesLawCap", lCap,
			"decodeRate", c.decodeRate,
			"prefillDurationSeconds", c.prefillDuration,
			"degraded", c.degraded,
			"reason", reason,
		)
	}

	decision := Decision{
		Limit:                  finalLimit,
		PrevLimit:              prevLimit,
		LittlesLawCap:          lCap,
		DecodeRate:             c.decodeRate,
		PrefillDurationSeconds: c.prefillDuration,
		Degraded:               c.degraded,
		Changed:                changed,
		Reason:                 reason,
	}
	c.observer.Observe(decision)
	return decision
}

func changeOrHold(prevLimit, nextLimit int64, reason Reason) Reason {
	if nextLimit == prevLimit {
		return ReasonHold
	}
	return reason
}

func isValidMetricFloat(v float64) bool {
	return isFinite(v) && v >= 0
}

func clampInt64(v, lo, hi int64) int64 {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

func clampFloatToInt64(v float64, lo, hi int64) int64 {
	if math.IsNaN(v) || v <= float64(lo) {
		return lo
	}
	if math.IsInf(v, 1) || v >= float64(hi) {
		return hi
	}
	return int64(v)
}

func saturatingAdd(a, b uint64) uint64 {
	if a > math.MaxUint64-b {
		return math.MaxUint64
	}
	return a + b
}

func maxTime(a, b time.Time) time.Time {
	if a.IsZero() || b.After(a) {
		return b
	}
	return a
}
