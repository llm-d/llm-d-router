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

package runner

import (
	"context"
	"encoding/hex"
	"errors"
	"time"

	"sigs.k8s.io/controller-runtime/pkg/log"

	configapiv1 "github.com/llm-d/llm-d-router/apix/config/v1"
	"github.com/llm-d/llm-d-router/pkg/epp/config"
	"github.com/llm-d/llm-d-router/pkg/epp/config/loader"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/scheduling"
	runserver "github.com/llm-d/llm-d-router/pkg/epp/server"
)

func (r *Runner) newRuntimeScheduler(opts *runserver.Options, initial *scheduling.Scheduler) requestcontrol.Scheduler {
	if !opts.WatchConfigFile {
		return initial
	}

	reloadable := scheduling.NewReloadableScheduler(initial)
	r.reloadableScheduler = reloadable
	metrics.RecordConfigGeneration(reloadable.Generation())
	return reloadable
}

func (r *Runner) runConfigWatcher(ctx context.Context, opts *runserver.Options) error {
	if ctx.Err() != nil {
		return nil
	}
	reloadable := r.reloadableScheduler
	profiles := append([]configapiv1.SchedulingProfile(nil), r.rawConfig.SchedulingProfiles...)
	logger := log.FromContext(ctx).WithName("config-reloader").WithValues("path", opts.ConfigFile)
	handleAttempt := func(attempt config.FileAttempt) {
		started := time.Now()
		if attempt.Err != nil {
			result := "read_error"
			if attempt.WatchError {
				result = "watch_error"
			}
			metrics.RecordConfigReload(result)
			logger.Error(attempt.Err, "config reload failed", "result", result, "generation", reloadable.Generation(), "duration", time.Since(started))
			return
		}

		hash := hex.EncodeToString(attempt.Hash[:6])
		candidate, schedulerConfig, buildErr := loader.BuildSchedulerForReload(attempt.Content, r.startupSourceConfig, profiles, r.PluginHandle, r.requestControlConfig.EndpointReservers(), opts.FeatureGates...)
		if buildErr != nil {
			result := "invalid"
			if errors.Is(buildErr, loader.ErrUnsupportedReload) {
				result = "unsupported"
			}
			metrics.RecordConfigReload(result)
			logger.Error(buildErr, "config reload failed", "result", result, "generation", reloadable.Generation(), "duration", time.Since(started), "contentHash", hash)
			return
		}
		if ctx.Err() != nil {
			return
		}

		generation := reloadable.Replace(candidate.WithDecisionRecorder(r.decisionRecorder))
		metrics.RecordConfigReload("success")
		metrics.RecordConfigReloadSuccess(generation)
		logger.Info("config reload completed", "result", "success", "generation", generation,
			"duration", time.Since(started), "contentHash", hash, "scheduler-config", schedulerConfig)
	}
	watcher, err := config.NewFileWatcher(opts.ConfigFile, r.startupConfigBytes, handleAttempt)
	if err != nil {
		metrics.RecordConfigReload("watch_error")
		logger.Error(err, "config file watch setup failed, falling back to polling")
		watcher = config.NewPollingFileWatcher(opts.ConfigFile, r.startupConfigBytes, handleAttempt)
	} else {
		logger.Info("watching config file for scheduling profile changes")
	}
	watcher.Run(ctx)
	return nil
}
