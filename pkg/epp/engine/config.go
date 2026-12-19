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

// Package engine holds the transport-neutral Endpoint Picker engine, session
// lifecycle, and configuration.
package engine

import (
	"time"

	"k8s.io/apimachinery/pkg/labels"
)

// DefaultPoolNamespace is used when PoolNamespace and the NAMESPACE env var are empty.
const DefaultPoolNamespace = "default"

// Config holds the Endpoint Picker configuration fields that do not depend on a
// transport, listener, or CLI flag parser.
type Config struct {
	// Configuration source.
	ConfigFile               string   // Path to the configuration file.
	ConfigText               string   // Configuration specified as text, in lieu of a file.
	WatchConfigFile          bool     // Watches ConfigFile and reloads supported changes.
	ObjectivesFile           string   // Objectives (name, priority) loaded in file-discovery mode.
	FeatureGates             []string // Feature gates applied on top of the configuration's featureGates.
	AllowExperimentalPlugins bool     // Allows loading of experimental Alpha plugins.

	// InferencePool, or an endpoint selector in lieu of a pool.
	PoolGroup                   string          // Kubernetes resource group of the InferencePool.
	PoolNamespace               string          // Namespace of the InferencePool.
	PoolName                    string          // Name of the InferencePool.
	EndpointSelector            labels.Selector // Selector to filter model server pods on.
	EndpointTargetPorts         []int           // Target ports of model server pods.
	DataParallelStartRankLabel  string          // Pod label holding the pod's index in a data-parallel group that spans pods.
	DisableEndpointSubsetFilter bool            // Disables respecting destination endpoint subset metadata in EPP.

	// Datalayer and plugin state.
	RefreshMetricsInterval           time.Duration // Interval to refresh metrics.
	RefreshPrometheusMetricsInterval time.Duration // Interval to flush Prometheus metrics.
	MetricsStalenessThreshold        time.Duration // Duration after which metrics are considered stale.
	PluginStateStalenessThreshold    time.Duration // Inactivity duration after which a request's plugin state is reaped.
	TotalQueuedRequestsMetric        string        // Prometheus metric specification for the number of queued requests.
	TotalRunningRequestsMetric       string        // Prometheus metric specification for the number of running requests.
	KVCacheUsagePercentageMetric     string        // Prometheus metric specification for the fraction of KV-cache blocks currently in use.
	LoRAInfoMetric                   string        // Prometheus metric specification for the LoRA info metrics.
	CacheInfoMetric                  string        // Prometheus metric specification for the cache info metrics.

	// Request handling.
	MaxRequestBodySize         int      // Maximum request body size in bytes; 0 means unlimited.
	RequestBodyMemoryLimit     int64    // Shared EPP buffered request-body byte limit.
	EmitEndpointScores         bool     // Enables emitting per-endpoint scheduler scores in the request-path dynamic metadata.
	EnableToolCallingTelemetry bool     // Enables tool-calling request and response telemetry.
	TraceBaggageKeys           []string // W3C Baggage keys recorded as attributes on the request span.
	// FairnessIDMetricLabelLimit caps the number of distinct fairness_id label values recorded on metrics; values
	// beyond the cap collapse to a single overflow series, and 0 collapses all of them. default-flow and
	// operator-configured fairness IDs do not count against the cap. Bounds metric cardinality in deployments with
	// many distinct fairness IDs.
	FairnessIDMetricLabelLimit int
}
