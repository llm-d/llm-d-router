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

package tokenizer

import (
	"errors"
	"fmt"
	"sync"
	"time"
)

const (
	defaultConcurrencyInitialLimit = 20
	defaultConcurrencyMinLimit     = 1
	defaultConcurrencyMaxLimit     = 1000
	// concurrencyBackoffRatio scales the limit down on each congested call.
	concurrencyBackoffRatio = 0.9
	// defaultTargetLatencyDivisor sets the default target latency to a
	// fraction of the render path's budget.
	defaultTargetLatencyDivisor = 4
)

// errRenderConcurrencyLimited is returned for a render call skipped because
// its render path was at its concurrency limit.
var errRenderConcurrencyLimited = errors.New("render concurrency limit reached")

// concurrencyLimitConfig enables the adaptive render concurrency limit. Empty
// fields use the defaults.
type concurrencyLimitConfig struct {
	// InitialLimit is the concurrency limit of each render path at startup.
	// Defaults to 20.
	InitialLimit int `json:"initialLimit,omitempty"`
	// MinLimit is the lowest the limit adapts to. Defaults to 1.
	MinLimit int `json:"minLimit,omitempty"`
	// MaxLimit is the highest the limit adapts to. Defaults to 1000.
	MaxLimit int `json:"maxLimit,omitempty"`
	// TargetLatency is the render latency above which a call counts as
	// congested (Go duration string). Defaults to a quarter of the render
	// path's budget.
	TargetLatency string `json:"targetLatency,omitempty"`
}

// renderConcurrencyLimiter caps in-flight render calls for one render path.
// The limit grows by one per limit's worth of calls that complete within the
// target latency while at least half the limit is in use, and shrinks by
// concurrencyBackoffRatio on each call that times out or exceeds the target.
// Calls over the limit skip rendering instead of queueing at the renderer.
type renderConcurrencyLimiter struct {
	minLimit      float64
	maxLimit      float64
	targetLatency time.Duration

	mu       sync.Mutex
	limit    float64
	inflight int
}

// newRenderConcurrencyLimiters returns one limiter per render path. budgets
// maps each render path to its render budget, the default target latency base.
func newRenderConcurrencyLimiters(cfg *concurrencyLimitConfig, budgets map[string]time.Duration) (map[string]*renderConcurrencyLimiter, error) {
	initial, minLimit, maxLimit := cfg.InitialLimit, cfg.MinLimit, cfg.MaxLimit
	if initial < 0 || minLimit < 0 || maxLimit < 0 {
		return nil, errors.New("invalid 'concurrencyLimit': limits must not be negative")
	}
	if minLimit == 0 {
		minLimit = defaultConcurrencyMinLimit
	}
	if maxLimit == 0 {
		maxLimit = max(defaultConcurrencyMaxLimit, minLimit)
	}
	if initial == 0 {
		initial = min(max(defaultConcurrencyInitialLimit, minLimit), maxLimit)
	}
	if minLimit > initial || initial > maxLimit {
		return nil, fmt.Errorf("invalid 'concurrencyLimit': need minLimit %d <= initialLimit %d <= maxLimit %d", minLimit, initial, maxLimit)
	}
	var target time.Duration
	if cfg.TargetLatency != "" {
		var err error
		if target, err = parsePositiveDuration(cfg.TargetLatency, 0); err != nil {
			return nil, fmt.Errorf("invalid 'concurrencyLimit.targetLatency': %w", err)
		}
	}
	limiters := make(map[string]*renderConcurrencyLimiter, len(budgets))
	for path, budget := range budgets {
		t := target
		if t == 0 {
			t = budget / defaultTargetLatencyDivisor
		}
		limiters[path] = &renderConcurrencyLimiter{
			minLimit:      float64(minLimit),
			maxLimit:      float64(maxLimit),
			targetLatency: t,
			limit:         float64(initial),
		}
	}
	return limiters, nil
}

// acquire reports whether a render call may start. An admitted call must be
// passed to release or complete.
func (l *renderConcurrencyLimiter) acquire() bool {
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.inflight >= int(l.limit) {
		return false
	}
	l.inflight++
	return true
}

// release ends an admitted call that did not render, without adapting the limit.
func (l *renderConcurrencyLimiter) release() {
	l.mu.Lock()
	defer l.mu.Unlock()
	l.inflight--
}

// complete ends an admitted render call with its latency and result label,
// adapts the limit, and returns the new limit.
func (l *renderConcurrencyLimiter) complete(latency time.Duration, result string) int {
	l.mu.Lock()
	defer l.mu.Unlock()
	inUse := l.inflight
	l.inflight--
	switch {
	case result == renderResultTimeout, result == renderResultSuccess && latency > l.targetLatency:
		l.limit = max(l.minLimit, l.limit*concurrencyBackoffRatio)
	case result == renderResultSuccess && float64(inUse) >= l.limit/2:
		// Growing while most of the limit is idle would let it drift far
		// above what the renderer has been shown to sustain.
		l.limit = min(l.maxLimit, l.limit+1/l.limit)
	}
	// Fast failures and cancellations say nothing about render capacity.
	return int(l.limit)
}

// currentLimit returns the limit, for the metric.
func (l *renderConcurrencyLimiter) currentLimit() int {
	l.mu.Lock()
	defer l.mu.Unlock()
	return int(l.limit)
}
