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

// Package sjf implements an ordering policy that favors requests with smaller processing cost
// (Shortest Job First), with a bound on overtaking.
//
// For detailed documentation, see README.md.
package sjf

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"time"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
)

// SJFOrderingPolicyType is the registration type for the SJF ordering policy.
//
// It orders requests by enqueue time plus a delay proportional to request size, using FCFS as a tie-breaker.
// For detailed documentation, see README.md.
const SJFOrderingPolicyType = "sjf-ordering-policy"

// Config is the JSON parameters block for the policy. Unset fields take their defaults.
type Config struct {
	// MaxDelaySeconds bounds which requests can be dispatched ahead of a request: only those that
	// arrived no more than MaxDelaySeconds after it. A request is ordered as if it arrived
	// MaxDelaySeconds*min(size/ReferenceBytes, 1) later. Zero orders FCFS. Defaults to 2.
	MaxDelaySeconds float64 `json:"maxDelaySeconds,omitempty"`

	// ReferenceBytes is the request size that receives the full MaxDelaySeconds. Defaults to 65536.
	ReferenceBytes uint64 `json:"referenceBytes,omitempty"`
}

func defaultConfig() Config {
	return Config{
		MaxDelaySeconds: 2,
		ReferenceBytes:  65536,
	}
}

func (c Config) validate() error {
	switch {
	case c.MaxDelaySeconds < 0:
		return fmt.Errorf("maxDelaySeconds must be >= 0, got %v", c.MaxDelaySeconds)
	case c.MaxDelaySeconds >= math.MaxInt64/float64(time.Second):
		return fmt.Errorf("maxDelaySeconds is too large, got %v", c.MaxDelaySeconds)
	case c.ReferenceBytes == 0:
		return errors.New("referenceBytes must be > 0")
	}
	return nil
}

func SJFOrderingPolicyFactory(name string, parameters *json.Decoder, _ plugin.Handle) (plugin.Plugin, error) {
	cfg := defaultConfig()
	if parameters != nil {
		if err := parameters.Decode(&cfg); err != nil {
			return nil, fmt.Errorf("invalid config for %s plugin %q: %w", SJFOrderingPolicyType, name, err)
		}
	}
	if err := cfg.validate(); err != nil {
		return nil, fmt.Errorf("%s plugin %q: %w", SJFOrderingPolicyType, name, err)
	}
	return newSJFPolicy(cfg).withName(name), nil
}

// SJFPolicy favors requests with smaller byte sizes.
// See the documentation for the exported SJFOrderingPolicyType constant for detailed behavioral guarantees.
type SJFPolicy struct {
	name string
	cfg  Config
	// maxDelay and nsPerByte are derived from cfg once because Less runs on every heap comparison.
	maxDelay  time.Duration
	nsPerByte float64
}

var _ flowcontrol.OrderingPolicy = &SJFPolicy{}

func newSJFPolicy(cfg Config) *SJFPolicy {
	maxDelayNs := cfg.MaxDelaySeconds * float64(time.Second)
	return &SJFPolicy{
		name:      SJFOrderingPolicyType,
		cfg:       cfg,
		maxDelay:  time.Duration(maxDelayNs),
		nsPerByte: maxDelayNs / float64(cfg.ReferenceBytes),
	}
}

func (p *SJFPolicy) withName(name string) *SJFPolicy {
	if name != "" {
		p.name = name
	}
	return p
}

func (p *SJFPolicy) Name() string {
	return p.name
}

// TypedName returns the type and name tuple of this plugin instance.
func (p *SJFPolicy) TypedName() plugin.TypedName {
	return plugin.TypedName{
		Type: SJFOrderingPolicyType,
		Name: p.name,
	}
}

// cost is the processing-cost estimate for an item. Items without a request are treated as the
// largest possible request.
func cost(item flowcontrol.QueueItemAccessor) uint64 {
	req := item.OriginalRequest()
	if req == nil {
		return math.MaxUint64
	}
	return req.ByteSize()
}

// delayedArrival is the enqueue time shifted by the size delay. The shift depends only on the item,
// so the order it produces does not change while items wait in the heap.
func (p *SJFPolicy) delayedArrival(item flowcontrol.QueueItemAccessor) time.Time {
	c := cost(item)
	if c >= p.cfg.ReferenceBytes {
		return item.EnqueueTime().Add(p.maxDelay)
	}
	return item.EnqueueTime().Add(time.Duration(float64(c) * p.nsPerByte))
}

// Less returns true if item 'a' should be dispatched before item 'b'.
// It orders by delayed arrival, using FCFS as a tie-breaker.
func (p *SJFPolicy) Less(a, b flowcontrol.QueueItemAccessor) bool {
	if a == nil && b == nil {
		return false
	}
	if a == nil { // Treat nil as lowest priority
		return false
	}
	if b == nil { // Treat non-nil 'a' as higher priority than nil 'b'
		return true
	}
	if p.maxDelay == 0 {
		return a.EnqueueTime().Before(b.EnqueueTime())
	}
	arrivalA, arrivalB := p.delayedArrival(a), p.delayedArrival(b)
	if !arrivalA.Equal(arrivalB) {
		return arrivalA.Before(arrivalB)
	}
	return a.EnqueueTime().Before(b.EnqueueTime())
}
