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

// ErrRestartRequired reports a config change a running pipeline cannot take.
var ErrRestartRequired = errors.New("the change needs a coordinator restart")

// PrepareReload checks next against current, the config p was built from,
// for the coordinator's config reload. Only the params of steps that are
// pipeline.Reconfigurable may change; any other change returns
// ErrRestartRequired. It prepares every changed step and returns a function
// that applies them all, or an error and changes nothing.
func PrepareReload(p *pipeline.Pipeline, current, next *config.Config) (func(), error) {
	if !reflect.DeepEqual(withoutStepParams(current), withoutStepParams(next)) {
		return nil, fmt.Errorf("%w: settings outside pipeline.steps[].params changed", ErrRestartRequired)
	}
	if err := validatePipeline(next.Pipeline); err != nil {
		return nil, err
	}
	workerFormat, err := next.Pipeline.ResolvedWorkerFormat()
	if err != nil {
		return nil, err
	}
	steps := p.Steps()
	var applies []func()
	for i, stepCfg := range next.Pipeline.Steps {
		if reflect.DeepEqual(current.Pipeline.Steps[i].Params, stepCfg.Params) {
			continue
		}
		step, ok := steps[i].(pipeline.Reconfigurable)
		if !ok {
			return nil, fmt.Errorf("%w: pipeline.steps[%d] (%s) params changed and the step cannot be reconfigured", ErrRestartRequired, i, stepCfg.Type)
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
