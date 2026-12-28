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
	"errors"
	"fmt"
	"math"
	"runtime/debug"
	"strings"
	"time"

	"k8s.io/apimachinery/pkg/labels"
	"k8s.io/apimachinery/pkg/util/sets"
	"sigs.k8s.io/controller-runtime/pkg/log"

	metricsutil "github.com/llm-d/llm-d-router/pkg/common/observability/metrics"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
)

const (
	// DefaultPoolNamespace is used when PoolNamespace is empty.
	DefaultPoolNamespace = "default"
	// DefaultMaxRequestBodySize is the default per-request body cap (32 MiB).
	DefaultMaxRequestBodySize = 32 << 20
	// defaultRequestBodyMemoryLimit is the fallback shared body budget (256 MiB)
	// when GOMEMLIMIT is unset.
	defaultRequestBodyMemoryLimit = 256 << 20
	// MinRefreshMetricsInterval is the minimum endpoint metrics polling interval.
	MinRefreshMetricsInterval = 50 * time.Millisecond

	defaultRefreshPrometheusMetricsInterval = 5 * time.Second
	defaultMetricsStalenessThreshold        = 2 * time.Second
)

// Config holds the Endpoint Picker configuration fields that do not depend on a
// transport, listener, or CLI flag parser.
type Config struct {
	// Configuration source.
	ConfigFile               string   // Path to the configuration file.
	ConfigText               string   // Configuration specified as text, in lieu of a file.
	WatchConfigFile          bool     // Watches ConfigFile and reloads supported changes.
	StartupConfigRevision    string   // Expected revision of the watched file at startup. Empty disables revision checks.
	ObjectivesFile           string   // Objectives loaded at startup with file discovery or an endpoint selector.
	FeatureGates             []string // Feature gates applied on top of the configuration's featureGates.
	AllowExperimentalPlugins bool     // Allows loading of experimental Alpha plugins.

	// InferencePool, or an endpoint selector in lieu of a pool.
	PoolGroup                   string          // Kubernetes resource group of the InferencePool.
	PoolNamespace               string          // Namespace of the InferencePool.
	PoolName                    string          // Name of the InferencePool.
	PodName                     string          // Running Pod name (for example from Downward API POD_NAME).
	EndpointSelector            labels.Selector // Selector to filter model server pods on.
	EndpointTargetPorts         []int           // Target ports of model server pods.
	DataParallelStartRankLabel  string          // Pod label holding the pod's index in a data-parallel group that spans pods.
	DisableEndpointSubsetFilter bool            // Disables respecting destination endpoint subset metadata in EPP.

	// Datalayer and plugin state.
	RefreshMetricsInterval           time.Duration // Interval to refresh metrics.
	RefreshPrometheusMetricsInterval time.Duration // Interval to flush Prometheus metrics.
	MetricsStalenessThreshold        time.Duration // Duration after which metrics are considered stale.
	PluginStateStalenessThreshold    time.Duration // Inactivity duration after which a request's plugin state is reaped.

	// Request handling.
	MaxRequestBodySize         int      // Maximum request body size in bytes; 0 means unlimited.
	RequestBodyMemoryLimit     int64    // Shared EPP buffered request-body byte limit.
	EmitEndpointScores         bool     // Enables emitting per-endpoint scheduler scores in the request-path dynamic metadata.
	EnableToolCallingTelemetry bool     // Enables tool-calling request and response telemetry.
	TraceBaggageKeys           []string // W3C Baggage keys recorded as attributes on the request span.
	// EnableRequestIDResponseHeader returns the resolved request ID to the client,
	// so a reported request can be found in the EPP logs and traces. On by default.
	EnableRequestIDResponseHeader bool
	// EnableTraceparentResponseHeader returns the request span's W3C trace context
	// to the client, which exposes trace IDs outside the cluster.
	EnableTraceparentResponseHeader bool
	// FairnessIDMetricLabelLimit caps the number of distinct fairness_id label values recorded on metrics; values
	// beyond the cap collapse to a single overflow series, and 0 collapses all of them. default-flow and
	// operator-configured fairness IDs do not count against the cap. Bounds metric cardinality in deployments with
	// many distinct fairness IDs.
	FairnessIDMetricLabelLimit int
}

// DefaultRequestBodyMemoryLimit returns one sixteenth of GOMEMLIMIT when set,
// or 256 MiB when GOMEMLIMIT is unset.
func DefaultRequestBodyMemoryLimit() int64 {
	if limit := debug.SetMemoryLimit(-1); limit > 0 && limit < math.MaxInt64 {
		if derived := limit / 16; derived > 0 {
			return derived
		}
		return 1
	}
	return defaultRequestBodyMemoryLimit
}

// DefaultMaxRequestBodySizeForLimit returns DefaultMaxRequestBodySize, or half
// of bodyLimit when that is smaller.
func DefaultMaxRequestBodySizeForLimit(bodyLimit int64) int {
	if bodyLimit > 0 {
		if half := max(bodyLimit/2, 1); half < int64(DefaultMaxRequestBodySize) {
			return int(half)
		}
	}
	return DefaultMaxRequestBodySize
}

// SanitizeSizeString trims s and drops one trailing B or b, so that
// resource.ParseQuantity accepts sizes such as 1GiB or 512MB.
func SanitizeSizeString(s string) string {
	s = strings.TrimSpace(s)
	if len(s) > 1 && (s[len(s)-1] == 'B' || s[len(s)-1] == 'b') {
		return s[:len(s)-1]
	}
	return s
}

// RemoveDuplicatePorts returns ports without repeated values, in their original
// order. The datastore creates one endpoint per target port, so a repeated port
// would register the same server twice.
func RemoveDuplicatePorts(ports []int) []int {
	seen := sets.NewInt()
	unique := make([]int, 0, len(ports))

	for _, val := range ports {
		if !seen.Has(val) {
			unique = append(unique, val)
			seen.Insert(val)
		}
	}
	return unique
}

// DefaultConfig returns a Config initialized with transport-neutral defaults.
func DefaultConfig() Config {
	bodyLimit := DefaultRequestBodyMemoryLimit()
	return Config{
		PoolGroup:                        routing.InferencePoolAPIGroup,
		EndpointTargetPorts:              []int{},
		RefreshMetricsInterval:           MinRefreshMetricsInterval,
		RefreshPrometheusMetricsInterval: defaultRefreshPrometheusMetricsInterval,
		MetricsStalenessThreshold:        defaultMetricsStalenessThreshold,
		PluginStateStalenessThreshold:    fwkplugin.DefaultStalenessThreshold,
		MaxRequestBodySize:               DefaultMaxRequestBodySizeForLimit(bodyLimit),
		RequestBodyMemoryLimit:           bodyLimit,
		EnableRequestIDResponseHeader:    true,
		FairnessIDMetricLabelLimit:       metricsutil.DefaultFairnessIDLabelLimit,
	}
}

// Validate checks transport-neutral Config settings and clamps
// RefreshMetricsInterval to MinRefreshMetricsInterval when lower.
func (c *Config) Validate() error {
	if c.EndpointSelector != nil {
		if err := ValidateEndpointTargetPorts(c.EndpointTargetPorts); err != nil {
			return err
		}
	}
	if err := ValidateConfigSource(c); err != nil {
		return err
	}
	if c.RefreshMetricsInterval < MinRefreshMetricsInterval {
		log.Log.WithName("engine-config").Info("Warning: refresh-metrics-interval below minimum, clamped",
			"requested", c.RefreshMetricsInterval, "effective", MinRefreshMetricsInterval)
		c.RefreshMetricsInterval = MinRefreshMetricsInterval
	}
	if c.RefreshPrometheusMetricsInterval <= 0 {
		return fmt.Errorf("refresh-prometheus-metrics-interval must be positive, got %v", c.RefreshPrometheusMetricsInterval)
	}
	if c.MaxRequestBodySize < 0 {
		return fmt.Errorf("max-request-body-size must be non-negative, got %d", c.MaxRequestBodySize)
	}
	if c.RequestBodyMemoryLimit <= 0 {
		return errors.New("request-body-memory-limit must be positive")
	}
	if c.MaxRequestBodySize > 0 && int64(c.MaxRequestBodySize) > c.RequestBodyMemoryLimit {
		return fmt.Errorf("max-request-body-size (%d) must not exceed request-body-memory-limit (%d)",
			c.MaxRequestBodySize, c.RequestBodyMemoryLimit)
	}
	if c.FairnessIDMetricLabelLimit < 0 {
		return fmt.Errorf("fairness-id-metric-label-limit must be non-negative, got %d", c.FairnessIDMetricLabelLimit)
	}
	if c.PluginStateStalenessThreshold <= 0 {
		return fmt.Errorf("plugin-state-staleness-threshold must be positive, got %v", c.PluginStateStalenessThreshold)
	}
	if c.PoolGroup != routing.InferencePoolAPIGroup {
		return fmt.Errorf("pool-group must be %q, got %q", routing.InferencePoolAPIGroup, c.PoolGroup)
	}
	if c.MetricsStalenessThreshold <= 0 {
		return fmt.Errorf("metrics-staleness-threshold must be positive, got %v", c.MetricsStalenessThreshold)
	}
	return nil
}

// ApplyProcessSettings applies process-wide settings carried on Config before
// plugins are instantiated or metrics are recorded.
func (c *Config) ApplyProcessSettings() {
	if c.PluginStateStalenessThreshold > 0 {
		fwkplugin.SetDefaultStalenessThreshold(c.PluginStateStalenessThreshold)
	}
	if c.FairnessIDMetricLabelLimit >= 0 {
		metricsutil.SetFairnessIDLabelLimit(c.FairnessIDMetricLabelLimit)
	}
}
