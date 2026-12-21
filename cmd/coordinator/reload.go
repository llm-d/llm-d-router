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

package main

import (
	"bytes"
	"context"
	"errors"
	"os"
	"time"

	"github.com/go-logr/logr"

	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	coordmetrics "github.com/llm-d/llm-d-router/pkg/coordinator/metrics"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline/builder"
)

// configWatchInterval is how often --watch-config-file reads the config file.
const configWatchInterval = 5 * time.Second

// watchConfig reads path every interval until ctx ends. A changed file is
// loaded and, when only the params of reconfigurable steps changed, applied
// to p without a restart. Any other change, or an invalid file, keeps the
// running config. current is the config p was built from, before flag
// overrides, and last the file content it was loaded from, so an edit made
// before the watch starts is still seen.
func watchConfig(ctx context.Context, log logr.Logger, path string, interval time.Duration, last []byte, current *config.Config, p *pipeline.Pipeline) {
	ticker := time.NewTicker(interval)
	defer ticker.Stop()
	var lastErr string
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
		}
		data, err := os.ReadFile(path) //#nosec G304 -- The operator supplies this path through --config.
		if err != nil {
			if err.Error() != lastErr {
				lastErr = err.Error()
				log.Error(err, "Reading config file failed, keeping the running config", "path", path)
			}
			continue
		}
		lastErr = ""
		if bytes.Equal(data, last) {
			continue
		}
		last = data
		next, err := config.Load(path)
		if err == nil {
			var apply func()
			if apply, err = builder.PrepareReload(p, current, next); err == nil {
				apply()
				current = next
				coordmetrics.IncConfigReload(coordmetrics.ConfigReloadSuccess)
				log.Info("Reloaded config file", "path", path)
				continue
			}
		}
		if errors.Is(err, builder.ErrRestartRequired) {
			coordmetrics.IncConfigReload(coordmetrics.ConfigReloadRestartRequired)
			log.Info("Config file changed in a way that needs a restart, keeping the running config", "path", path, "reason", err.Error())
			continue
		}
		coordmetrics.IncConfigReload(coordmetrics.ConfigReloadInvalid)
		log.Error(err, "Invalid config file, keeping the running config", "path", path)
	}
}
