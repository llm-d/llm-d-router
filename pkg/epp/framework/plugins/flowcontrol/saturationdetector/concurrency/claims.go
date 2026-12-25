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

package concurrency

import (
	"fmt"
	"math"
	"slices"
	"sync"
)

// stageClaims counts the admitted requests that endpoints have no load for yet: on every stage while a
// request has a dispatch reservation, and otherwise on the stages it holds.
type stageClaims struct {
	mu       sync.Mutex
	requests map[string]claim
	// dispatched counts the requests with a dispatch reservation. heldOnly counts the holds of the
	// other requests by stage.
	dispatched int64
	heldOnly   map[string]int64
	runAhead   map[string]int64
}

type claim struct {
	dispatched bool
	held       []string
}

func newStageClaims() *stageClaims {
	return &stageClaims{
		requests: map[string]claim{},
		heldOnly: map[string]int64{},
		runAhead: map[string]int64{},
	}
}

// on returns the requests that count against the stage, and the stage's run-ahead limit. Endpoints
// that are not split by stage serve every stage, so each request counts there. Without holds, only
// dispatch reservations count and there is no run-ahead.
func (c *stageClaims) on(stage string, withoutHolds bool) (requests, runAhead int64) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if withoutHolds {
		return c.dispatched, 0
	}
	if stage == "" {
		return int64(len(c.requests)), 0
	}
	return c.dispatched + c.heldOnly[stage], c.runAhead[stage]
}

// update runs change on the request's claim, moves the counts with it and returns what change returns.
func (c *stageClaims) update(requestID string, change func(*claim) bool) bool {
	if requestID == "" {
		return false
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	r := c.requests[requestID]
	c.count(r, -1)
	changed := change(&r)
	c.count(r, 1)
	if r.dispatched || len(r.held) > 0 {
		c.requests[requestID] = r
	} else {
		delete(c.requests, requestID)
	}
	return changed
}

func (c *stageClaims) count(r claim, delta int64) {
	if r.dispatched {
		c.dispatched += delta
		return
	}
	for _, stage := range r.held {
		c.heldOnly[stage] += delta
	}
}

// AcquireHold implements flowcontrol.StageHoldTracker.
func (d *detector) AcquireHold(requestID, stage string) bool {
	return d.claims.update(requestID, func(r *claim) bool {
		if slices.Contains(r.held, stage) {
			return false
		}
		r.held = append(r.held, stage)
		return true
	})
}

// ReleaseHold implements flowcontrol.StageHoldTracker.
func (d *detector) ReleaseHold(requestID, stage string) bool {
	return d.claims.update(requestID, func(r *claim) bool {
		i := slices.Index(r.held, stage)
		if i < 0 {
			return false
		}
		r.held = slices.Delete(r.held, i, i+1)
		return true
	})
}

// SetRunAheadLimit implements flowcontrol.StageHoldTracker. Saturation counts no requests in tokens
// mode, so a hold would not be visible there.
func (d *detector) SetRunAheadLimit(stage string, limit int64) error {
	if limit < 0 || limit > math.MaxInt32 {
		return fmt.Errorf("run-ahead limit must be between 0 and %d, got %d", math.MaxInt32, limit)
	}
	if d.config.mode == modeTokens {
		return fmt.Errorf("%s does not count requests that hold the %s stage in %q mode; use %q or %q",
			d.typedName, stage, modeTokens, modeRequests, modeHybrid)
	}
	d.claims.mu.Lock()
	defer d.claims.mu.Unlock()
	d.claims.runAhead[stage] = limit
	return nil
}

// WithLoadTransition implements flowcontrol.StageHoldTracker.
func (d *detector) WithLoadTransition(fn func()) {
	d.transitionMu.Lock()
	defer d.transitionMu.Unlock()
	fn()
}
