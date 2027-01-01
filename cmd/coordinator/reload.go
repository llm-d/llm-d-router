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
	"context"
	"errors"

	"github.com/go-logr/logr"

	"github.com/llm-d/llm-d-router/pkg/common/filewatch"
	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline/builder"
)

// runConfigWatcher watches the config file at path until ctx ends, with the
// EPP's file watcher, and applies each change to p through configReload.
// startupBytes is the content the coordinator started from.
func runConfigWatcher(ctx context.Context, log logr.Logger, path string, startupBytes []byte, startup *config.Config, p *pipeline.Pipeline) {
	log = log.WithName("config-reloader").WithValues("path", path)
	reload := configReload(log, path, startup, p)
	watcher, err := filewatch.NewFileWatcher(path, startupBytes, reload)
	if err != nil {
		log.Error(err, "config file watch setup failed, falling back to polling")
		watcher = filewatch.NewPollingFileWatcher(path, startupBytes, reload)
	} else {
		log.Info("watching config file for reconfigurable step changes")
	}
	watcher.Run(ctx)
}

// configReload returns the handler of each changed config file content. It
// parses the bytes the watcher read and, when only the params of
// reconfigurable steps differ from startup, the config p was built from
// before flag overrides, applies them. Any other change, or an invalid file,
// keeps the running config and is logged as an error.
func configReload(log logr.Logger, path string, startup *config.Config, p *pipeline.Pipeline) func(filewatch.FileAttempt) {
	return func(attempt filewatch.FileAttempt) {
		if attempt.Err != nil {
			log.Error(attempt.Err, "config reload failed, keeping the running config", "result", "read_error")
			return
		}
		next, err := config.LoadBytes(path, attempt.Content)
		var apply func()
		if err == nil {
			apply, err = builder.PrepareReload(p, startup, next)
		}
		if err != nil {
			result := "invalid"
			if errors.Is(err, builder.ErrUnsupportedReload) {
				result = "unsupported"
			}
			log.Error(err, "config reload failed, keeping the running config", "result", result)
			return
		}
		apply()
		log.Info("config reload completed", "result", "success")
	}
}
