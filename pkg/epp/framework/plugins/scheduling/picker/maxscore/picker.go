/*
Copyright 2025 The Kubernetes Authors.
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

// Package maxscore implements a scheduling picker that selects the endpoint(s) with the highest
// score calculated during the scoring phase.
//
// For detailed behavioral intent and configuration, see the package README.
package maxscore

import (
	"cmp"
	"context"
	"encoding/json"
	"fmt"
	"math"
	"slices"
	"strings"
	"sync"

	"github.com/hashicorp/golang-lru/v2/simplelru"
	"sigs.k8s.io/controller-runtime/pkg/log"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/picker"
)

const (
	// MaxScorePickerType is the registered name of the max score picker plugin.
	MaxScorePickerType = "max-score-picker"

	// maxTieCounters bounds each of the pool and tie rotation caches.
	maxTieCounters = 1024
)

// compile-time type validation
var _ fwksched.Picker = &MaxScorePicker{}

// MaxScorePickerFactory defines the factory function for MaxScorePicker.
func MaxScorePickerFactory(name string, rawParameters *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
	parameters := picker.PickerParameters{MaxNumOfEndpoints: picker.DefaultMaxNumOfEndpoints}
	if rawParameters != nil {
		if err := rawParameters.Decode(&parameters); err != nil {
			return nil, fmt.Errorf("failed to parse the parameters of the '%s' picker - %w", MaxScorePickerType, err)
		}
	}

	return NewMaxScorePicker(parameters.MaxNumOfEndpoints).WithName(name), nil
}

// NewMaxScorePicker initializes a new MaxScorePicker and returns its pointer.
func NewMaxScorePicker(maxNumOfEndpoints int) *MaxScorePicker {
	if maxNumOfEndpoints <= 0 {
		maxNumOfEndpoints = picker.DefaultMaxNumOfEndpoints // on invalid configuration value, fallback to default value
	}

	return &MaxScorePicker{
		typedName:         fwkplugin.TypedName{Type: MaxScorePickerType, Name: MaxScorePickerType},
		maxNumOfEndpoints: maxNumOfEndpoints,
	}
}

// MaxScorePicker picks endpoint(s) with the highest score calculated during the scoring phase.
type MaxScorePicker struct {
	typedName         fwkplugin.TypedName
	maxNumOfEndpoints int // maximum number of endpoints to pick

	mu       sync.Mutex
	pools    *simplelru.LRU[uint64, int]
	counters *simplelru.LRU[tieKey, int]
}

type tieKey struct {
	pool, tier uint64
	start      int // A fallback tie must not advance the same endpoints' first-choice rotation.
}

// WithName sets the picker's name
func (p *MaxScorePicker) WithName(name string) *MaxScorePicker {
	p.typedName.Name = name
	return p
}

// TypedName returns the type and name tuple of this plugin instance.
func (p *MaxScorePicker) TypedName() fwkplugin.TypedName {
	return p.typedName
}

// Pick selects the endpoint(s) with the highest score calculated during the scoring phase.
func (p *MaxScorePicker) Pick(ctx context.Context, scoredEndpoints []*fwksched.ScoredEndpoint) *fwksched.ProfileRunResult {
	logger := log.FromContext(ctx)
	if logger.V(logutil.DEBUG).Enabled() {
		logger.V(logutil.DEBUG).Info("Selecting endpoints from candidates sorted by max score", "max-num-of-endpoints", p.maxNumOfEndpoints,
			"num-of-candidates", len(scoredEndpoints), "scored-endpoints", fwksched.EndpointScores(scoredEndpoints))
	}

	slices.SortFunc(scoredEndpoints, func(i, j *fwksched.ScoredEndpoint) int { // highest score first, ties by name
		if i.Score > j.Score {
			return -1
		}
		if i.Score < j.Score {
			return 1
		}
		a, b := i.GetMetadata().GetNamespacedName(), j.GetMetadata().GetNamespacedName()
		return cmp.Or(strings.Compare(a.Namespace, b.Namespace), strings.Compare(a.Name, b.Name))
	})

	pool := picker.PoolKey(scoredEndpoints)
	initial := p.nextPoolCounter(pool)
	for start := 0; start < len(scoredEndpoints) && start < p.maxNumOfEndpoints; {
		end := start + 1
		for end < len(scoredEndpoints) && scoredEndpoints[end].Score == scoredEndpoints[start].Score {
			end++
		}
		if end-start > 1 {
			tier := scoredEndpoints[start:end]
			key := tieKey{pool: pool, tier: pool, start: start}
			if len(tier) < len(scoredEndpoints) {
				key.tier = picker.PoolKey(tier)
			}
			picker.RotateScoredEndpoints(tier, p.nextCounter(key, len(tier), initial))
		}
		start = end
	}

	// if we have enough endpoints to return keep only the "maxNumOfEndpoints" highest scored endpoints
	if p.maxNumOfEndpoints < len(scoredEndpoints) {
		scoredEndpoints = scoredEndpoints[:p.maxNumOfEndpoints]
	}

	targetEndpoints := make([]fwksched.Endpoint, len(scoredEndpoints))
	for i, scoredEndpoint := range scoredEndpoints {
		targetEndpoints[i] = scoredEndpoint
	}

	return &fwksched.ProfileRunResult{TargetEndpoints: targetEndpoints}
}

// Advance once per pick so new and evicted ties do not all start at the first name.
func (p *MaxScorePicker) nextPoolCounter(pool uint64) int {
	p.mu.Lock()
	defer p.mu.Unlock()

	if p.pools == nil {
		p.pools, _ = simplelru.NewLRU[uint64, int](maxTieCounters, nil)
	}
	c, _ := p.pools.Peek(pool)
	p.pools.Add(pool, (c+1)%math.MaxInt)
	return c
}

func (p *MaxScorePicker) nextCounter(key tieKey, size, initial int) int {
	p.mu.Lock()
	defer p.mu.Unlock()

	if p.counters == nil {
		// Evict cold ties without resetting the rotation of frequently used ones.
		p.counters, _ = simplelru.NewLRU[tieKey, int](maxTieCounters, nil)
	}
	c, ok := p.counters.Peek(key)
	if !ok {
		c = initial % size
	}
	p.counters.Add(key, (c+1)%size)
	return c
}
