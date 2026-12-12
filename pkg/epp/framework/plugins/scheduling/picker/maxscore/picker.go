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

	"sigs.k8s.io/controller-runtime/pkg/log"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/picker"
)

const (
	// MaxScorePickerType is the registered name of the max score picker plugin.
	MaxScorePickerType = "max-score-picker"

	// maxTieCounters caps the per-pool state as pods come and go.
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
	counters map[uint64]int // round-robin position per candidate pool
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

	// RotateScoredEndpoints provides deterministic round-robin tie-breaking
	// for equal-score candidates. Rotating within each equal-score tier ensures
	// traffic is distributed evenly without distortion from lower-scoring endpoints.
	counter := p.nextCounter(picker.PoolKey(scoredEndpoints))
	for start := 0; start < len(scoredEndpoints) && start < p.maxNumOfEndpoints; {
		end := start + 1
		for end < len(scoredEndpoints) && scoredEndpoints[end].Score == scoredEndpoints[start].Score {
			end++
		}
		if end-start > 1 {
			picker.RotateScoredEndpoints(scoredEndpoints[start:end], counter)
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

// nextCounter returns the next round-robin position for the candidate pool poolKey.
// The position belongs to this picker, so another picker instance does not move it.
// Prefill and decode share one picker but rotate independently unless they see the same pods.
func (p *MaxScorePicker) nextCounter(poolKey uint64) int {
	p.mu.Lock()
	defer p.mu.Unlock()

	if p.counters == nil || len(p.counters) >= maxTieCounters {
		p.counters = make(map[uint64]int)
	}
	c := p.counters[poolKey]
	p.counters[poolKey] = (c + 1) % math.MaxInt
	return c
}
