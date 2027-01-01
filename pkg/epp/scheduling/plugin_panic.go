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

package scheduling

import (
	"context"
	"fmt"
	"runtime/debug"

	"github.com/go-logr/logr"

	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

// pluginPanic is a panic in a plugin hook, raised again by guardPlugin with
// the plugin it came from, for Schedule to fail the cycle with.
type pluginPanic struct {
	extensionPoint string
	plugin         fwkplugin.TypedName
}

func (p *pluginPanic) Error() string {
	return fmt.Sprintf("%s plugin %s panicked", p.extensionPoint, p.plugin)
}

// guardPlugin is deferred around one plugin hook call. A panic in the hook is
// logged with its stack, counted in plugin_panics_total and raised again as a
// *pluginPanic, which Schedule turns into the error of the scheduling cycle.
// The plugin is not skipped: a filter that panics must not let through the
// candidates it would have removed.
func guardPlugin(logger logr.Logger, extensionPoint string, name fwkplugin.TypedName) {
	r := recover()
	if r == nil {
		return
	}
	metrics.RecordPluginPanic(extensionPoint, name.Type, name.Name)
	logger.Error(fmt.Errorf("%v", r), "Plugin panicked", "extensionPoint", extensionPoint, "plugin", name,
		"stack", string(debug.Stack()))
	panic(&pluginPanic{extensionPoint: extensionPoint, plugin: name})
}

func callFilter(ctx context.Context, logger logr.Logger, filter fwksched.Filter, name fwkplugin.TypedName,
	request *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) []fwksched.Endpoint {
	defer guardPlugin(logger, filterExtensionPoint, name)
	return filter.Filter(ctx, request, endpoints)
}

func callScorer(ctx context.Context, logger logr.Logger, scorer *WeightedScorer, name fwkplugin.TypedName,
	request *fwksched.InferenceRequest, endpoints []fwksched.Endpoint, dst []float64) map[fwksched.Endpoint]float64 {
	defer guardPlugin(logger, scorerExtensionPoint, name)
	if dst != nil {
		scorer.Scorer.(indexedScorer).ScoreInto(ctx, request, endpoints, dst)
		return nil
	}
	return scorer.Score(ctx, request, endpoints)
}

func callPicker(ctx context.Context, logger logr.Logger, picker fwksched.Picker, name fwkplugin.TypedName,
	scored []*fwksched.ScoredEndpoint) *fwksched.ProfileRunResult {
	defer guardPlugin(logger, pickerExtensionPoint, name)
	return picker.Pick(ctx, scored)
}

func (s *Scheduler) pickProfiles(ctx context.Context, logger logr.Logger, name fwkplugin.TypedName,
	request *fwksched.InferenceRequest, results map[string]*fwksched.ProfileRunResult) map[string]fwksched.SchedulerProfile {
	defer guardPlugin(logger, profilePickerExtensionPoint, name)
	return s.profileHandler.Pick(ctx, request, s.profiles, results)
}

func (s *Scheduler) processResults(ctx context.Context, logger logr.Logger, name fwkplugin.TypedName,
	request *fwksched.InferenceRequest, results map[string]*fwksched.ProfileRunResult) (*fwksched.SchedulingResult, error) {
	defer guardPlugin(logger, processProfilesResultsExtensionPoint, name)
	return s.profileHandler.ProcessResults(ctx, request, results)
}
