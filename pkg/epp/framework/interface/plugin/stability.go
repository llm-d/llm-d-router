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

package plugin

// StabilityLevel defines the stability level of a plugin (Alpha, Beta, or Stable).
type StabilityLevel string

const (
	// StabilityAlpha indicates an experimental plugin with no backwards-compatibility guarantees.
	StabilityAlpha StabilityLevel = "Alpha"
	// StabilityBeta indicates a feature-complete plugin following the +2 minor release deprecation policy.
	StabilityBeta StabilityLevel = "Beta"
	// StabilityStable indicates a production-grade plugin guaranteed to be backwards compatible.
	StabilityStable StabilityLevel = "Stable"
)

// PluginMetadata holds stability and lifecycle metadata for a registered plugin type.
type PluginMetadata struct {
	Type               string
	Stability          StabilityLevel
	Deprecated         bool
	DeprecatedIn       string
	ScheduledRemovalIn string
	ReplacementType    string
	// KubernetesDiscovery marks an endpoint discovery plugin whose endpoints
	// come from Kubernetes objects it watches through datalayer notification
	// sources. When such a plugin is the configured discovery plugin, the EPP
	// selects the run mode with a Kubernetes controller manager instead of the
	// run mode without Kubernetes. See RegisterKubernetesDiscovery.
	KubernetesDiscovery bool
	// Rebuildable marks a plugin that config hot reload replaces with a new
	// instance when its parameters change. See RegisterRebuildable.
	Rebuildable bool
}
