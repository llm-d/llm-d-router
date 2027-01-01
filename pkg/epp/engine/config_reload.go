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

package engine

import (
	"context"
	"encoding/hex"
	"errors"
	"time"

	"sigs.k8s.io/controller-runtime/pkg/log"

	configapiv1 "github.com/llm-d/llm-d-router/apix/config/v1"
	"github.com/llm-d/llm-d-router/pkg/epp/config"
	"github.com/llm-d/llm-d-router/pkg/epp/config/loader"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/scheduling/decisionhistory"
)

// NewRuntimeScheduler wraps initial in a ReloadableScheduler and records its
// initial generation when watchConfigFile is true. Otherwise it returns
// initial directly and a nil ReloadableScheduler.
func NewRuntimeScheduler(watchConfigFile bool, initial *scheduling.Scheduler) (requestcontrol.Scheduler, *scheduling.ReloadableScheduler) {
	if !watchConfigFile {
		return initial, nil
	}

	reloadable := scheduling.NewReloadableScheduler(initial)
	metrics.RecordConfigGeneration(reloadable.Generation())
	return reloadable, reloadable
}

// ConfigReloaderConfig holds the startup configuration snapshot and hooks used
// to watch a configuration file and hot-reload scheduling profiles.
type ConfigReloaderConfig struct {
	ConfigFile          string
	FeatureGates        []string
	StartupSourceConfig *configapiv1.EndpointPickerConfig
	StartupConfigBytes  []byte
	Profiles            []configapiv1.SchedulingProfile
	PluginHandle        fwkplugin.Handle
	Scheduler           *scheduling.ReloadableScheduler
	DecisionRecorder    *decisionhistory.Recorder
	// Reservers are wired into every reloaded scheduler, as at startup: without
	// them a reload would silently stop reserving picks, and a scoreAtPick
	// scorer would read load that no longer changes at pick time.
	Reservers []fwksched.EndpointReserver
	// OnReload, when set, receives the scheduling profiles of each applied reload.
	OnReload func(profiles []configapiv1.SchedulingProfile)
}

// RunConfigWatcher watches cfg.ConfigFile and replaces cfg.Scheduler when
// supported scheduling-profile changes are written, until ctx is canceled.
func RunConfigWatcher(ctx context.Context, cfg ConfigReloaderConfig) error {
	if cfg.ConfigFile == "" {
		return errors.New("config reloader requires ConfigFile")
	}
	if cfg.Scheduler == nil {
		return errors.New("config reloader requires Scheduler")
	}
	if cfg.StartupSourceConfig == nil {
		return errors.New("config reloader requires StartupSourceConfig")
	}
	if cfg.PluginHandle == nil {
		return errors.New("config reloader requires PluginHandle")
	}
	if ctx.Err() != nil {
		return nil
	}
	reloadable := cfg.Scheduler
	profiles := append([]configapiv1.SchedulingProfile(nil), cfg.Profiles...)
	logger := log.FromContext(ctx).WithName("config-reloader").WithValues("path", cfg.ConfigFile)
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
		reload, buildErr := loader.BuildReload(attempt.Content, cfg.StartupSourceConfig, profiles, cfg.PluginHandle, cfg.Reservers, cfg.FeatureGates...)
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

		reload.Apply()
		generation := reloadable.Replace(reload.Scheduler.WithDecisionRecorder(cfg.DecisionRecorder))
		if cfg.OnReload != nil {
			cfg.OnReload(reload.SchedulingProfiles)
		}
		metrics.RecordConfigReload("success")
		metrics.RecordConfigReloadSuccess(generation)
		logger.Info("config reload completed", "result", "success", "generation", generation,
			"duration", time.Since(started), "contentHash", hash, "scheduler-config", reload.SchedulerConfig)
	}
	watcher, err := config.NewFileWatcher(cfg.ConfigFile, cfg.StartupConfigBytes, handleAttempt)
	if err != nil {
		metrics.RecordConfigReload("watch_error")
		logger.Error(err, "config file watch setup failed, falling back to polling")
		watcher = config.NewPollingFileWatcher(cfg.ConfigFile, cfg.StartupConfigBytes, handleAttempt)
	} else {
		logger.Info("watching config file for scheduling profile changes")
	}
	watcher.Run(ctx)
	return nil
}
