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

// Package policyguard recovers and records panics of flow-control policy
// plugins.
package policyguard

import (
	"fmt"
	"runtime/debug"

	"github.com/go-logr/logr"
	"sigs.k8s.io/controller-runtime/pkg/log"

	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

// Recover is deferred around one policy call. A panic in the policy is logged
// with its stack and counted in plugin_panics_total, and the deferring function
// returns its zero results.
func Recover(extensionPoint string, policy fwkplugin.Plugin) {
	if r := recover(); r != nil {
		Record(log.Log, r, extensionPoint, policy)
	}
}

// Record logs r, a recovered panic of policy, with its stack and counts it in
// plugin_panics_total. The deferred function that recovered r calls it, so that
// the stack still shows where the policy panicked.
func Record(logger logr.Logger, r any, extensionPoint string, policy fwkplugin.Plugin) {
	name := policy.TypedName()
	metrics.RecordPluginPanic(extensionPoint, name.Type, name.Name)
	Log(logger, r, extensionPoint, name, string(debug.Stack()))
}

// Log writes the standard error entry for a recovered policy panic with a
// caller-supplied stack trace.
func Log(logger logr.Logger, r any, extensionPoint string, name fwkplugin.TypedName, stack string) {
	logger.Error(fmt.Errorf("%v", r), "Plugin panicked", "extensionPoint", extensionPoint, "plugin", name,
		"stack", stack)
}
