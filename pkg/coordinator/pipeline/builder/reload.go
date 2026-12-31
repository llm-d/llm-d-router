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

package builder

import (
	"errors"
	"fmt"
	"reflect"

	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
)

// ErrUnsupportedReload reports a config change that a running pipeline cannot
// take: it needs a coordinator restart.
var ErrUnsupportedReload = errors.New("the change needs a coordinator restart")

// PrepareReload checks next, a newly loaded config, against startup, the
// config p was built from, for the coordinator's config reload. Settings
// outside pipeline.steps[].params, and the params of steps that are not
// pipeline.Reconfigurable, must equal startup's: otherwise it returns
// ErrUnsupportedReload until the coordinator restarts, as the EPP's reload
// does. Every Reconfigurable step is prepared with next's params, so
// returning to an earlier split applies too. It returns a function that
// applies them all, or an error and changes nothing.
func PrepareReload(p *pipeline.Pipeline, startup, next *config.Config) (func(), error) {
	if !reflect.DeepEqual(withoutStepParams(startup), withoutStepParams(next)) {
		return nil, fmt.Errorf("%w: settings outside pipeline.steps[].params changed", ErrUnsupportedReload)
	}
	steps := p.Steps()
	if len(steps) != len(next.Pipeline.Steps) {
		return nil, fmt.Errorf("%w: the pipeline has %d steps, the config %d", ErrUnsupportedReload, len(steps), len(next.Pipeline.Steps))
	}
	if err := validatePipeline(next.Pipeline); err != nil {
		return nil, err
	}
	workerFormat, err := next.Pipeline.ResolvedWorkerFormat()
	if err != nil {
		return nil, err
	}
	var applies []func()
	for i, stepCfg := range next.Pipeline.Steps {
		step, ok := steps[i].(pipeline.Reconfigurable)
		if !ok {
			if !reflect.DeepEqual(startup.Pipeline.Steps[i].Params, stepCfg.Params) {
				return nil, fmt.Errorf("%w: pipeline.steps[%d] (%s) params changed and the step cannot be reconfigured", ErrUnsupportedReload, i, stepCfg.Type)
			}
			continue
		}
		apply, err := step.PrepareReconfigure(stepParams(stepCfg, next.Pipeline, workerFormat))
		if err != nil {
			return nil, fmt.Errorf("pipeline.steps[%d] (%s): %w", i, stepCfg.Type, err)
		}
		applies = append(applies, apply)
	}
	return func() {
		for _, apply := range applies {
			apply()
		}
	}, nil
}

// withoutStepParams returns cfg without the step params and the load-time
// notes, the part a reload must leave unchanged.
func withoutStepParams(cfg *config.Config) config.Config {
	out := *cfg
	out.DeprecatedKeys, out.DeprecatedAliases = nil, nil
	out.Pipeline.Steps = make([]config.StepConfig, len(cfg.Pipeline.Steps))
	for i, s := range cfg.Pipeline.Steps {
		out.Pipeline.Steps[i] = config.StepConfig{Type: s.Type}
	}
	return out
}
